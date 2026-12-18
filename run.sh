#!/usr/bin/env bash
# =============================================================================
# Full benchmark launcher (detached with nohup, 3 seeds in parallel on 1 GPU).
#
# Stage 1: full SOTA benchmark, all methods EXCEPT sam_novel2
#   - 19 methods, combos: ovarian / breast (all 6 breast datasets) / thyroid
#   - seeds 42, 0, 100 -> 3 processes launched simultaneously on ONE GPU
#   - 100 epochs (override EPOCHS), manual GT multi-box prompts, validation loss-only
#   - ONLY 3 result files + 3 log files for this stage:
#       logs_results/results_seed42.json   + logs_results/log_seed42.txt
#       logs_results/results_seed0.json    + logs_results/log_seed0.txt
#       logs_results/results_seed100.json  + logs_results/log_seed100.txt
#   - one checkpoint per method/seed, overwritten across source domains
#
# Stage 2 (after all 3 Stage-1 seed processes finish): SAM-novel2 ablation
#   - cases: hyper_sam_lora / hyper_n24_k3_nomix / hyper_n24_k3_mix
#   - seeds 42, 0, 100 -> 3 processes launched simultaneously on the same GPU
#   - ADDITIONAL 3 result files + 3 log files for this stage:
#       logs_results/results_sam_novel2_seed42.json  + logs_results/log_sam_novel2_seed42.txt
#       logs_results/results_sam_novel2_seed0.json   + logs_results/log_sam_novel2_seed0.txt
#       logs_results/results_sam_novel2_seed100.json + logs_results/log_sam_novel2_seed100.txt
#
# Bootstrap: cd ~ -> cd KhoaVM -> source khoa-env -> cd y_DG.
# Supervisor runs detached with nohup and cd's to the repo itself.
# Ctrl-C here stops only tail, not the runs.
#
# Follow stage 1: tail -F logs_results/log_seed*.txt
# Follow stage 2: tail -F logs_results/log_sam_novel2_seed*.txt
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

DEVICE="${DEVICE:-cuda:3}"
SEEDS="${SEEDS:-42,0,100}"
SEEDS_CSV="${SEEDS// /,}"
SEEDS_LIST="${SEEDS_CSV//,/ }"
COMBOS="${COMBOS:-ovarian,breast,thyroid}"
EPOCHS="${EPOCHS:-100}"
PROMPT_METHOD="${PROMPT_METHOD:-gt}"
SOTA_METHODS="${SOTA_METHODS:-medsam,sammed2d,ultrasam,unet,dualnormalization,mi_segnet,maxstyle,sam,transsam,cosam,nora,dapsam,sammed,desam,masam,samus,sr_sam,bussam,medsa}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE="$DEVICE"
export PROMPT_METHOD
export SOTA_METHODS
export SOTA_EPOCHS="$EPOCHS"
export COMBOS
export EPOCHS
export SEEDS_CSV
export SEEDS_LIST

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

echo "project : $REPO"
echo "device  : $DEVICE (all 3 seeds share this GPU, in parallel)"
echo "combos  : $COMBOS"
echo "seeds   : $SEEDS_CSV"
echo "epochs  : $EPOCHS"
echo "prompt  : $PROMPT_METHOD (multi-box GT)"
echo "stage 1 : full SOTA (19 methods, excluding sam_novel2)"
echo "methods : $SOTA_METHODS"
echo "stage 1 files: results_seed<seed>.json | log_seed<seed>.txt"
echo "stage 2 : SAM-novel2 ablation (baseline / nomix n24k3 / mix 1p n24k3)"
echo "stage 2 files: results_sam_novel2_seed<seed>.json | log_sam_novel2_seed<seed>.txt"
echo "weights : per-method weights/<method>/; SAM-novel2 -> $WEIGHT_DIR"

# One detached supervisor: Stage 1 (3 seeds parallel) -> Stage 2 (3 seeds parallel).
# Supervisor stdout/stderr goes to /dev/null so no extra log file is created.
nohup bash -c '
set -e
cd "$REPO"
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE="$DEVICE"
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export PYTHONWARNINGS=ignore
export PROMPT_METHOD="$PROMPT_METHOD"

PIDS=()
for seed in $SEEDS_LIST; do
    seed_log="$OUT_DIR/log_seed${seed}.txt"
    nohup env \
        SEED="$seed" \
        PYTHONHASHSEED="$seed" \
        SOTA_SEEDS="$seed" \
        SOTA_LOG_FILE="$seed_log" \
        SOTA_RESULTS_FILE="$OUT_DIR/results_seed${seed}.json" \
        SOTA_EPOCHS="$EPOCHS" \
        PROMPT_METHOD="$PROMPT_METHOD" \
        CUDA_DEVICE="$DEVICE" \
        python3 -u -m DG.sota.run_sota \
            --study none \
            --combos "$COMBOS" \
            --methods "$SOTA_METHODS" \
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

PIDS=()
for seed in $SEEDS_LIST; do
    nohup env \
        SEED="$seed" \
        PYTHONHASHSEED="$seed" \
        CUDA_DEVICE="$DEVICE" \
        PROMPT_METHOD="$PROMPT_METHOD" \
        SAM_NOVEL2_STUDY=ablation \
        SAM_NOVEL2_COMBOS="$COMBOS" \
        SAM_NOVEL2_EPOCHS="$EPOCHS" \
        SAM_NOVEL2_RESULTS_FILE="$OUT_DIR/results_sam_novel2_seed${seed}.json" \
        SAM_NOVEL2_WEIGHT_DIR="$WEIGHT_DIR" \
        python3 -u -m DG.sam_novel2.main_h \
        > "$OUT_DIR/log_sam_novel2_seed${seed}.txt" 2>&1 &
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
    echo "STAGE 2 FAILED: at least one seed process exited non-zero" >> "$OUT_DIR/log_sam_novel2_seed${FIRST_SEED}.txt"
    exit 1
fi
' < /dev/null > /dev/null 2>&1 &

echo "Supervisor started (pid $!)"
echo "Follow stage 1: tail -F $OUT_DIR/log_seed*.txt"
echo "Follow stage 2: tail -F $OUT_DIR/log_sam_novel2_seed*.txt"
echo "Stop  : pkill -f 'DG[.]sota[.]run_sota|DG[.]sam_novel2[.]main_h'"
SEED_LOGS=()
for seed in $SEEDS_LIST; do
    SEED_LOGS+=("$OUT_DIR/log_seed${seed}.txt")
done
tail -F "${SEED_LOGS[@]}"
