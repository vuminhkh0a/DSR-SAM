#!/usr/bin/env bash
# =============================================================================
# SAM-novel2 study launcher: 3 seeds x one case grid, one GPU.
#
# One `DG.sam_novel2.main_h` process per seed (STUDY defaults to `hyper_1p`).
# Each process runs every case of the grid on every source of both combos
# (in-domain test first, then the two out-of-domain targets):
#       breast  : BUS_UC, BUSBRA, BUSI_WHU
#       ovarian : OTU, OVATUS, USOVA
# i.e. grid_cases x 6 source runs per seed.
#
# Studies (SAM_NOVEL2_STUDY, see DG/sam_novel2/cases.py):
#   hyper_1p (default) 25 cases: N x K grid with band amplitude mixing and ONE
#                      donor image PER SAMPLE shared by every band
#                      (moe_multi_partner_image=False); no baseline case.
#   hyper_mp           25 cases: same grid, one donor image PER BAND
#                      (moe_multi_partner_image=True); no baseline case.
#   hyper              26 cases: baseline + the same N x K grid, no mixing.
#   ablation           3 cases: baseline / n24_k3_nomix / n24_k3_mix.
#
# NOTHING here truncates an existing artifact.  Every study writes to its own
# tag, so in-flight runs are untouched:
#   logs_results/results_sam_novel2_<TAG>_seed<seed>.json  (new file)
#   logs_results/log_sam_novel2_<TAG>_seed<seed>.txt       (appended)
#   weights/sam_novel2/sam_novel2_seed<seed>_best.pth
#                               (3 files total, one per seed, overwritten on
#                                every new best validation loss)
# TAG defaults to STUDY, so hyper_1p never collides with the earlier
# `multi_partner` / `hyper_mp` / `ablation` runs (their files are untouched;
# in particular the partial `hyper_mp` run is left on disk as-is).
#
# Settings (all overridable in the environment):
#   STUDY=hyper_1p            case grid (hyper_1p | hyper_mp | hyper | ablation)
#   SEEDS="42 0 100"          seeds, one detached process each
#   DEVICE=cuda:3             physical GPU id (exported as CUDA_DEVICE)
#   COMBOS="breast,ovarian"   both by default
#   EPOCHS=<n>                optional; default is the CONFIG value (100)
#   TAG=<name>                optional override of the artifact tag
#   EXTRA=<flags>             optional extra CLI flags (none needed today)
#
# Bootstrap mirrors the previous launcher: cd ~ -> cd KhoaVM -> source khoa-env
# -> cd y_DG, then `nohup ... &` so the runs survive a closed terminal/SSH
# session.  Ctrl-C here stops only the tail, not the runs.
# Follow: tail -F logs_results/log_sam_novel2_<TAG>_seed*.txt
# Stop  : pkill -f 'DG[.]sam_novel2[.]main_h'    (does not touch main.py)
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

STUDY="${STUDY:-hyper_1p}"
SEEDS="${SEEDS:-42 0 100}"
# ONE GPU: every seed process runs on this same physical device, in parallel.
DEVICE="${DEVICE:-cuda:3}"
COMBOS="${COMBOS:-breast,ovarian}"
TAG="${TAG:-$STUDY}"

# Reduce allocator fragmentation: several seeds share one GPU.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE="$DEVICE"
export PROMPT_METHOD="${PROMPT_METHOD:-gt}"
export SAM_NOVEL2_STUDY="$STUDY"
export SAM_NOVEL2_COMBOS="$COMBOS"

# Absolute output paths so nothing depends on cwd.
OUT_DIR="${OUT_DIR:-logs_results}"
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$REPO/$OUT_DIR" ;; esac
WEIGHTS="${WEIGHTS:-$REPO/weights}"
WEIGHT_DIR="$WEIGHTS/sam_novel2"
export SAM_NOVEL2_WEIGHT_DIR="$WEIGHT_DIR"
if [ -n "${EPOCHS:-}" ]; then
    export SAM_NOVEL2_EPOCHS="$EPOCHS"
fi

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
echo "study   : $STUDY"
echo "device  : $DEVICE (all seeds share it, in parallel)"
echo "combos  : $COMBOS"
echo "seeds   : $SEEDS"
echo "tag     : $TAG"
echo "epochs  : ${EPOCHS:-CONFIG default (100)}"
echo "results : $OUT_DIR/results_sam_novel2_${TAG}_seed<seed>.json"
echo "logs    : $OUT_DIR/log_sam_novel2_${TAG}_seed<seed>.txt (append)"
echo "weights : $WEIGHT_DIR"

# `touch` does not truncate; `>>` appends to whatever is already there.
SEED_LOGS=()
for seed in $SEEDS; do
    log="$OUT_DIR/log_sam_novel2_${TAG}_seed${seed}.txt"
    touch "$log"
    SEED_LOGS+=("$log")
    SEED="$seed" PYTHONHASHSEED="$seed" \
    SAM_NOVEL2_RESULTS_FILE="$OUT_DIR/results_sam_novel2_${TAG}_seed${seed}.json" \
        nohup python3 -u -m DG.sam_novel2.main_h ${EXTRA:-} \
        < /dev/null >> "$log" 2>&1 &
    echo "seed $seed started (pid $!) -> $log"
done

echo "Follow: tail -F $OUT_DIR/log_sam_novel2_${TAG}_seed*.txt"
echo "Stop  : pkill -f 'DG[.]sam_novel2[.]main_h'   (main.py is unaffected)"
tail -F "${SEED_LOGS[@]}"
