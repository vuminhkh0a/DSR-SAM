#!/usr/bin/env bash
# =============================================================================
# Benchmark launcher (detached with nohup, one GPU per seed).
#
# Current defaults start Stage 2 only for seed0 on cuda:2:
#   RUN_STAGE1=0, RUN_STAGE2=1, SEEDS=0, DEVICES=cuda:2,
#   COMBOS=ovarian,breast,thyroid,
#   SAM_NOVEL2_STUDIES=ablation,hyper_1p,hyper_mp.
# Stage 2 runs main_h once per (study, seed) and writes per-study files:
#   logs_results/results_sam_novel2_<study>_seed<seed>.json
#   logs_results/log_sam_novel2_<study>_seed<seed>.txt
#   - 50 epochs / patience 5, manual GT multi-box prompts, validation loss-only
#   - one checkpoint per case/seed, overwritten across source domains
# Override SEEDS/DEVICES/COMBOS/SAM_NOVEL2_STUDIES to change the SAM-novel2 run.
# Set RUN_STAGE1=1 to run the SOTA Stage 1 benchmark before Stage 2:
#   SOTA_METHODS=masam,samus, SOTA_DATASETS=BUSBRA,BUSI_WHU,BUSI,BrEaST,BUS_UCLM
#   Stage 1 writes logs_results/results_seed<seed>.json | log_seed<seed>.txt
#   (override SOTA_METHODS/SOTA_DATASETS for other subsets).
#
# Bootstrap: cd ~ -> cd KhoaVM -> source khoa-env -> cd y_DG.
# Supervisor runs detached with nohup and cd's to the repo itself.
# Ctrl-C here stops only tail, not the runs.
#
# Follow stage 1: tail -F logs_results/log_seed*.txt
# Follow stage 2: tail -F logs_results/log_sam_novel2_*_seed*.txt
# Stop: pkill -f 'DG[.]sota[.]run_sota|DG[.]sam_novel2[.]main_h'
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

# One physical GPU per seed, paired by position.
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
SOTA_METHODS="${SOTA_METHODS:-masam,samus}"
SOTA_DATASETS="${SOTA_DATASETS:-BUSBRA,BUSI_WHU,BUSI,BrEaST,BUS_UCLM}"
RUN_STAGE1="${RUN_STAGE1:-0}"
RUN_STAGE2="${RUN_STAGE2:-1}"
SAM_NOVEL2_STUDIES="${SAM_NOVEL2_STUDIES:-ablation,hyper_1p,hyper_mp}"

read -r -a SEED_ARR <<< "$SEEDS_LIST"
read -r -a DEVICE_ARR <<< "$DEVICES_LIST"
if [ "${#SEED_ARR[@]}" -ne "${#DEVICE_ARR[@]}" ]; then
    echo "ERROR: SEEDS (${SEEDS_CSV}) and DEVICES (${DEVICES_CSV}) must have the same length"
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export REPO
export PROMPT_METHOD
export SOTA_METHODS
export SOTA_DATASETS
export SOTA_EPOCHS="$EPOCHS"
export SOTA_PATIENCE="$PATIENCE"
export SAM_NOVEL2_EPOCHS="$EPOCHS"
export SAM_NOVEL2_PATIENCE="$PATIENCE"
export RUN_STAGE1
export RUN_STAGE2
export SAM_NOVEL2_STUDIES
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
WEIGHT_DIR="$WEIGHTS/sam_novel2"
export OUT_DIR
export WEIGHTS
export WEIGHT_DIR
export SAM_NOVEL2_WEIGHT_DIR="$WEIGHT_DIR"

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
echo "devices : $DEVICES_CSV (one GPU per seed, in parallel)"
echo "mapping : $MAPPING"
echo "combos  : $COMBOS"
echo "datasets: $SOTA_DATASETS"
echo "seeds   : $SEEDS_CSV"
echo "epochs  : $EPOCHS | patience: $PATIENCE"
echo "prompt  : $PROMPT_METHOD (multi-box GT)"
echo "stage 1 : $(if [ "$RUN_STAGE1" = "1" ]; then echo 'SOTA methods (excluding sam_novel2)'; else echo 'SKIPPED (RUN_STAGE1=0)'; fi)"
echo "methods : $SOTA_METHODS"
echo "stage 1 files: results_seed<seed>.json | log_seed<seed>.txt"
echo "stage 2 : $(if [ "$RUN_STAGE2" = "1" ]; then echo "SAM-novel2 studies: $SAM_NOVEL2_STUDIES"; else echo 'SKIPPED (RUN_STAGE2=0)'; fi)"
echo "stage 2 files: results_sam_novel2_<study>_seed<seed>.json | log_sam_novel2_<study>_seed<seed>.txt"
echo "weights : per-method weights/<method>/; SAM-novel2 -> $WEIGHT_DIR"

# One detached supervisor: Stage 1 (optional) -> Stage 2 (per-study/seed).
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

if [ "$RUN_STAGE1" = "1" ]; then
    PIDS=()
    for idx in "${!SEED_ARR[@]}"; do
        seed="${SEED_ARR[$idx]}"
        dev="${DEVICE_ARR[$idx]}"
        seed_log="$OUT_DIR/log_seed${seed}.txt"
        nohup env \
            SEED="$seed" \
            PYTHONHASHSEED="$seed" \
            SOTA_SEEDS="$seed" \
            SOTA_LOG_FILE="$seed_log" \
            SOTA_RESULTS_FILE="$OUT_DIR/results_seed${seed}.json" \
            SOTA_EPOCHS="$EPOCHS" \
            SOTA_PATIENCE="$PATIENCE" \
            PROMPT_METHOD="$PROMPT_METHOD" \
            CUDA_DEVICE="$dev" \
            python3 -u -m DG.sota.run_sota \
                --study none \
                --combos "$COMBOS" \
                --methods "$SOTA_METHODS" \
                --datasets "$SOTA_DATASETS" \
            > "$seed_log" 2>&1 &
        PIDS+=("$!")
    done
    FAILED=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            FAILED=1
        fi
    done
    if [ "$FAILED" -ne 0 ]; then
        FIRST_SEED="${SEEDS_LIST%% *}"
        echo "STAGE 1 FAILED: at least one seed process exited non-zero" >> "$OUT_DIR/log_seed${FIRST_SEED}.txt"
        exit 1
    fi
fi

if [ "$RUN_STAGE2" = "1" ]; then
    STUDY_LIST="${SAM_NOVEL2_STUDIES//,/ }"
    for study in $STUDY_LIST; do
        PIDS=()
        for idx in "${!SEED_ARR[@]}"; do
            seed="${SEED_ARR[$idx]}"
            dev="${DEVICE_ARR[$idx]}"
            study_log="$OUT_DIR/log_sam_novel2_${study}_seed${seed}.txt"
            study_results="$OUT_DIR/results_sam_novel2_${study}_seed${seed}.json"
            nohup env \
                SEED="$seed" \
                PYTHONHASHSEED="$seed" \
                CUDA_DEVICE="$dev" \
                PROMPT_METHOD="$PROMPT_METHOD" \
                SAM_NOVEL2_STUDY="$study" \
                SAM_NOVEL2_COMBOS="$COMBOS" \
                SAM_NOVEL2_EPOCHS="$EPOCHS" \
                SAM_NOVEL2_PATIENCE="$PATIENCE" \
                SAM_NOVEL2_RESULTS_FILE="$study_results" \
                SAM_NOVEL2_WEIGHT_DIR="$WEIGHT_DIR" \
                python3 -u -m DG.sam_novel2.main_h \
                > "$study_log" 2>&1 &
            PIDS+=("$!")
        done
        FAILED=0
        for pid in "${PIDS[@]}"; do
            if ! wait "$pid"; then
                FAILED=1
            fi
        done
        if [ "$FAILED" -ne 0 ]; then
            FIRST_SEED="${SEEDS_LIST%% *}"
            echo "STAGE 2 ($study) FAILED: at least one seed process exited non-zero" >> "$OUT_DIR/log_sam_novel2_${study}_seed${FIRST_SEED}.txt"
            exit 1
        fi
    done
fi
' < /dev/null > /dev/null 2>&1 &

echo "Supervisor started (pid $!)"
echo "Follow stage 1: tail -F $OUT_DIR/log_seed*.txt"
echo "Follow stage 2: tail -F $OUT_DIR/log_sam_novel2_*_seed*.txt"
echo "Stop  : pkill -f 'DG[.]sota[.]run_sota|DG[.]sam_novel2[.]main_h'"
if [ "$RUN_STAGE1" = "1" ]; then
    SEED_LOGS=()
    for seed in $SEEDS_LIST; do
        SEED_LOGS+=("$OUT_DIR/log_seed${seed}.txt")
    done
    tail -F "${SEED_LOGS[@]}"
elif [ "$RUN_STAGE2" = "1" ]; then
    STUDY_LOGS=()
    for seed in $SEEDS_LIST; do
        for study in ${SAM_NOVEL2_STUDIES//,/ }; do
            STUDY_LOGS+=("$OUT_DIR/log_sam_novel2_${study}_seed${seed}.txt")
        done
    done
    tail -F "${STUDY_LOGS[@]}"
fi
