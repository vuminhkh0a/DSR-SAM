#!/usr/bin/env bash
# =============================================================================
# SAM-novel3 two-stage launcher (detached with nohup, one GPU per seed).
#
# Stages (default, sequential):
#   stage 1 hyper    : baseline hyper_sam_lora + 3 x 3 x 3 grid over
#                      N_band (4,8,16), N_expert (4,8,16), k (1,2,3),
#                      all novel modules on, mix_amplitude=True,
#                      multi_partner_image=False; writes
#                      results_sam_novel3_hyper_seed<seed>.json and
#                      sam_novel3_hyper_best.json.
#   stage 2 ablation : sam_lora / mbpfmoe_only / mbpfmoe_fa / mbpfmoe_fa_twa,
#                      modules-on cases inherit the best hyper MoE config from
#                      sam_novel3_hyper_best.json; writes
#                      results_sam_novel3_ablation_seed<seed>.json and
#                      sam_novel3_ablation_best.json.
#
# Defaults:
#   SEEDS=0, DEVICES=cuda:2, COMBOS=ovarian,breast,thyroid,
#   EPOCHS=50, PATIENCE=5, PROMPT_METHOD=gt
#
# Each (study, seed) runs DG.sam_novel3.main_h and writes:
#   logs_results/results_sam_novel3_<study>_seed<seed>.json
#   logs_results/log_sam_novel3_<study>_seed<seed>.txt
#   logs_results/sam_novel3_<study>_best.json
#   weights/sam_novel3/sam_novel3_<tag>_seed<seed>_best.pth
#   (one checkpoint per case/seed, overwritten across source domains)
#
# Override SEEDS/DEVICES/COMBOS/EPOCHS/PATIENCE as needed.  Set
# SAM_NOVEL3_STAGES="hyper" (or "ablation") to run only one stage;
# SAM_NOVEL3_STUDY is still accepted as a single-stage override.
#
# Bootstrap: cd ~ -> cd KhoaVM -> source khoa-env -> cd y_DG.
# Supervisor runs detached with nohup and cd's to the repo itself.
# Ctrl-C here stops only tail, not the runs.
#
# Follow: tail -F logs_results/log_sam_novel3_*_seed*.txt
# Stop  : pkill -f 'DG[.]sam_novel3[.]main_h'
# =============================================================================
set -u

# Home -> KhoaVM -> venv -> y_DG.
cd "$HOME" || exit 1
cd KhoaVM || exit 1
source khoa-env/bin/activate
cd y_DG || { echo "ERROR: cannot cd to ~/KhoaVM/y_DG"; exit 1; }
REPO="$PWD"

export PYTHONWARNINGS=ignore
# .env's CUDA_DEVICE is a PHYSICAL id; do not let the caller mask it.
unset CUDA_VISIBLE_DEVICES

if [ -n "${SAM_NOVEL3_STAGES:-}" ]; then
    STAGES="$SAM_NOVEL3_STAGES"
elif [ -n "${SAM_NOVEL3_STUDY:-}" ]; then
    STAGES="$SAM_NOVEL3_STUDY"
else
    STAGES="hyper ablation"
fi
STAGES="${STAGES//,/ }"
DEVICES="${DEVICES:-cuda:2}"
DEVICES_CSV="${DEVICES// /,}"
DEVICES_LIST="${DEVICES_CSV//,/ }"
SEEDS="${SEEDS:-0}"
SEEDS_CSV="${SEEDS// /,}"
SEEDS_LIST="${SEEDS_CSV//,/ }"
COMBOS="${COMBOS:-ovarian,breast,thyroid}"
EPOCHS="${EPOCHS:-50}"
PATIENCE="${PATIENCE:-5}"
PROMPT_METHOD="${PROMPT_METHOD:-gt}"

read -r -a SEED_ARR <<< "$SEEDS_LIST"
read -r -a DEVICE_ARR <<< "$DEVICES_LIST"
if [ "${#SEED_ARR[@]}" -ne "${#DEVICE_ARR[@]}" ]; then
    echo "ERROR: SEEDS (${SEEDS_CSV}) and DEVICES (${DEVICES_CSV}) must have the same length"
    exit 1
fi
for study in $STAGES; do
    case "$study" in
        hyper|ablation) ;;
        *) echo "ERROR: unsupported stage '$study' (use hyper/ablation)"; exit 1 ;;
    esac
done
if [ -z "$(echo $STAGES)" ]; then
    echo "ERROR: no stages selected"
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export REPO
export PROMPT_METHOD
export SAM_NOVEL3_STAGES="$STAGES"
export SAM_NOVEL3_STUDY="$(echo $STAGES | awk '{print $1}')"
export SAM_NOVEL3_EPOCHS="$EPOCHS"
export SAM_NOVEL3_PATIENCE="$PATIENCE"
export SAM_NOVEL3_COMBOS="$COMBOS"
export SAM_NOVEL3_SEEDS="$SEEDS_CSV"
export COMBOS
export EPOCHS
export PATIENCE
export SEEDS_CSV
export SEEDS_LIST
export DEVICES_CSV
export DEVICES_LIST

# Absolute output paths so nothing depends on cwd.
OUT_DIR="${OUT_DIR:-logs_results}"
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$REPO/$OUT_DIR" ;; esac
WEIGHTS="${WEIGHTS:-$REPO/weights}"
WEIGHT_DIR="${SAM_NOVEL3_WEIGHT_DIR:-$WEIGHTS/sam_novel3}"
case "$WEIGHT_DIR" in /*) ;; *) WEIGHT_DIR="$REPO/$WEIGHT_DIR" ;; esac
export OUT_DIR
export SAM_NOVEL3_OUT_DIR="$OUT_DIR"
export WEIGHTS
export WEIGHT_DIR
export SAM_NOVEL3_WEIGHT_DIR="$WEIGHT_DIR"

if ! mkdir -p "$OUT_DIR" "$WEIGHT_DIR"; then
    echo "ERROR: cannot create $OUT_DIR or $WEIGHT_DIR"
    echo "       user=$(id -un) dir=$REPO"
    echo "       fix permissions: chmod -R u+rwX,g+rwX \"$OUT_DIR\" \"$WEIGHTS\""
    exit 1
fi
if [ ! -w "$OUT_DIR" ] || [ ! -w "$WEIGHT_DIR" ]; then
    echo "ERROR: $OUT_DIR or $WEIGHT_DIR is not writable by $(id -un)"
    exit 1
fi

MAPPING=""
for idx in "${!SEED_ARR[@]}"; do
    MAPPING+="seed${SEED_ARR[$idx]}->${DEVICE_ARR[$idx]} "
done

echo "project : $REPO"
echo "stages  : $STAGES (sequential)"
echo "devices : $DEVICES_CSV (one GPU per seed, in parallel)"
echo "mapping : $MAPPING"
echo "combos  : $COMBOS"
echo "seeds   : $SEEDS_CSV"
echo "epochs  : $EPOCHS | patience: $PATIENCE"
echo "prompt  : $PROMPT_METHOD (multi-box GT)"
for study in $STAGES; do
    echo "  stage $study -> results: $OUT_DIR/results_sam_novel3_${study}_seed<seed>.json | log: $OUT_DIR/log_sam_novel3_${study}_seed<seed>.txt"
done
echo "weights : $WEIGHT_DIR (per case/seed, overwritten across sources)"

# One detached supervisor: stage 1 hyper then stage 2 ablation, one process
# per seed on its paired GPU per stage.  After each stage, select the best
# configuration from the per-seed results (writes sam_novel3_<study>_best.json).
# Supervisor stdout/stderr goes to /dev/null so no extra log file is created.
nohup bash -c '
set -e
cd "$REPO"
unset CUDA_VISIBLE_DEVICES
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export PYTHONWARNINGS=ignore
export PROMPT_METHOD="$PROMPT_METHOD"

read -r -a SEED_ARR <<< "$SEEDS_LIST"
read -r -a DEVICE_ARR <<< "$DEVICES_LIST"

for study in $SAM_NOVEL3_STAGES; do
    PIDS=()
    for idx in "${!SEED_ARR[@]}"; do
        seed="${SEED_ARR[$idx]}"
        dev="${DEVICE_ARR[$idx]}"
        study_log="$OUT_DIR/log_sam_novel3_${study}_seed${seed}.txt"
        study_results="$OUT_DIR/results_sam_novel3_${study}_seed${seed}.json"
        nohup env \
            SEED="$seed" \
            PYTHONHASHSEED="$seed" \
            CUDA_DEVICE="$dev" \
            PROMPT_METHOD="$PROMPT_METHOD" \
            SAM_NOVEL3_STUDY="$study" \
            SAM_NOVEL3_COMBOS="$COMBOS" \
            SAM_NOVEL3_EPOCHS="$SAM_NOVEL3_EPOCHS" \
            SAM_NOVEL3_PATIENCE="$SAM_NOVEL3_PATIENCE" \
            SAM_NOVEL3_RESULTS_FILE="$study_results" \
            SAM_NOVEL3_OUT_DIR="$OUT_DIR" \
            SAM_NOVEL3_WEIGHT_DIR="$WEIGHT_DIR" \
            python3 -u -m DG.sam_novel3.main_h \
            > "$study_log" 2>&1 &
        PIDS+=("$!")
    done

    FAILED=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            FAILED=1
        fi
    done
    FIRST_SEED="${SEED_ARR[0]}"
    if [ "$FAILED" -ne 0 ]; then
        echo "SAM-novel3 study ($study) FAILED: at least one seed process exited non-zero" >> "$OUT_DIR/log_sam_novel3_${study}_seed${FIRST_SEED}.txt"
        exit 1
    fi

    # Pick the best configuration from this stage before the next stage starts
    # (the ablation stage reads sam_novel3_hyper_best.json).
    SAM_NOVEL3_STUDY="$study" \
    SAM_NOVEL3_SEEDS="$SEEDS_CSV" \
    SAM_NOVEL3_OUT_DIR="$OUT_DIR" \
    SAM_NOVEL3_WEIGHT_DIR="$WEIGHT_DIR" \
    CUDA_DEVICE="${DEVICE_ARR[0]}" \
    python3 -u -m DG.sam_novel3.run_studies --select-only \
        >> "$OUT_DIR/log_sam_novel3_${study}_seed${FIRST_SEED}.txt" 2>&1
done
' < /dev/null > /dev/null 2>&1 &

echo "Supervisor started (pid $!)"
echo "Follow: tail -F $OUT_DIR/log_sam_novel3_*_seed*.txt"
echo "Stop  : pkill -f 'DG[.]sam_novel3[.]main_h'"

STUDY_LOGS=()
for study in $STAGES; do
    for seed in $SEEDS_LIST; do
        STUDY_LOGS+=("$OUT_DIR/log_sam_novel3_${study}_seed${seed}.txt")
    done
done
if [ "${#STUDY_LOGS[@]}" -gt 0 ]; then
    tail -F "${STUDY_LOGS[@]}"
fi
