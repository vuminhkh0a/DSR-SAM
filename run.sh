#!/usr/bin/env bash
# =============================================================================
# SAM-novel2 study launcher: 3 seeds -> 3 logs + 3 results.
#
# One `DG.sam_novel2.run_studies` orchestrator, which spawns one process per
# seed - ALL THREE ON THE SAME SINGLE GPU (cuda:3 by default, in parallel) -
# and then picks the winning case.  This launcher runs the ABLATION study
# only: 3 cases on BOTH combos, all three sources each
#       ovarian : OTU, OVATUS, USOVA
#       breast  : BUS_UC, BUSBRA, BUSI_WHU
#       cases   : hyper_sam_lora | hyper_n24_k3_nomix | hyper_n24_k3_mix
# (the 26-case grid is run from the Python entrypoint with
#  SAM_NOVEL2_STUDY=hyper, not from this script).
#
# Band amplitude mixing is a model config (`moe_mix_amplitude`); it is on by
# default everywhere except the `hyper` grid and the *_nomix ablation case.
#
# Artifacts per seed <seed> in SEEDS={42,0,100}:
#   logs_results/log_sam_novel2_ablation_seed<seed>.txt
#   logs_results/results_sam_novel2_ablation_seed<seed>.json
#   weights/sam_novel2/sam_novel2_seed<seed>_..._best.pth
# plus logs_results/sam_novel2_ablation_best.json at the end.
#
# Settings (all overridable in the environment):
#   SEEDS="42 0 100"                  seeds, one process per seed
#   DEVICES="cuda:3"                  ONE physical GPU; all seeds share it
#   EPOCHS=100                        epochs per run
#   COMBOS="breast,ovarian"           SOTA-style combo split; both by default
#                                     (breast first, same order as the Nov 28
#                                     hyper study)
#
# The orchestrator detaches every seed process (start_new_session=True) and
# this script only `tail -F`s their logs, so the runs survive a closed
# terminal, VS Code or the SSH session (but not a reboot).  Ctrl-C here stops
# only the tail.
# Follow: tail -F logs_results/log_sam_novel2_ablation_seed*.txt
# Stop  : pkill -f 'DG[.]sam_novel2[.]main_h'
#         pkill -f 'DG[.]sam_novel2[.]run_studies'
#
# Bootstrap mirrors ICCR-Net/run.sh: cd ~ -> cd KhoaVM -> source khoa-env ->
# cd y_DG.  Launch is always `nohup ... &`; ask the user before running it.
#
# The previous SOTA-benchmark launcher is still in git history:
#   git show HEAD:run.sh
# =============================================================================
set -u

# Same bootstrap as ICCR-Net/run.sh: home -> KhoaVM -> venv -> y_DG.
cd ~ || exit 1
cd KhoaVM || exit 1
source khoa-env/bin/activate
cd y_DG || { echo "ERROR: cannot cd to ~/KhoaVM/y_DG"; exit 1; }
REPO="$PWD"
export PYTHONWARNINGS=ignore
# .env's CUDA_DEVICE is a PHYSICAL id; do not let the caller mask it.
unset CUDA_VISIBLE_DEVICES

SEEDS="${SEEDS:-42 0 100}"
# ONE GPU: every seed process runs on this same physical device, in parallel.
# (Set DEVICES="cuda:3,cuda:2,cuda:0" to go back to one GPU per seed.)
DEVICES="${DEVICES:-cuda:3}"
EPOCHS="${EPOCHS:-100}"
COMBOS="${COMBOS:-breast,ovarian}"
# Ablation only.  The hyper grid stays available through the Python
# entrypoints (SAM_NOVEL2_STUDY=hyper ...), not through this script.
STUDY="ablation"

# Reduce allocator fragmentation on long runs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# run_studies reads comma-separated lists.
export SAM_NOVEL2_STUDY="$STUDY"
export SAM_NOVEL2_SEEDS="$(echo $SEEDS | tr -s ' ' ',')"
export SAM_NOVEL2_DEVICES="$DEVICES"
export SAM_NOVEL2_EPOCHS="$EPOCHS"
export SAM_NOVEL2_COMBOS="$COMBOS"
# One device + PARALLEL=1 => every seed runs at once on that device.
export SAM_NOVEL2_PARALLEL="${SAM_NOVEL2_PARALLEL:-1}"
export PROMPT_METHOD="${PROMPT_METHOD:-gt}"

# Absolute output paths so the orchestrator and its children never depend on
# cwd.
OUT_DIR="${OUT_DIR:-logs_results}"
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$REPO/$OUT_DIR" ;; esac
WEIGHTS="$REPO/weights"
if ! mkdir -p "$OUT_DIR" "$WEIGHTS/sam_novel2"; then
    echo "ERROR: cannot create $OUT_DIR or $WEIGHTS/sam_novel2"
    echo "       user=$(id -un) dir=$REPO"
    echo "       fix permissions: chmod -R u+rwX,g+rwX \"$REPO/logs_results\" \"$WEIGHTS\""
    exit 1
fi
if [ ! -w "$OUT_DIR" ]; then
    echo "ERROR: $OUT_DIR is not writable by $(id -un)"
    exit 1
fi
export SAM_NOVEL2_OUT_DIR="$OUT_DIR"

LAUNCH_LOG="$OUT_DIR/log_sam_novel2_study_${STUDY}.txt"

echo "project : $REPO"
echo "outputs : $OUT_DIR"
echo "study   : $STUDY | combos=$COMBOS"
echo "seeds   : $SAM_NOVEL2_SEEDS"
echo "devices : $DEVICES (all seeds on this one GPU, in parallel)"
echo "epochs  : $EPOCHS"

# nohup + `&`: the orchestrator survives SIGHUP from a closed terminal/SSH
# session, and its children are started with start_new_session=True.
touch "$LAUNCH_LOG"
nohup python3 -u -m DG.sam_novel2.run_studies < /dev/null >> "$LAUNCH_LOG" 2>&1 &
LAUNCH_PID=$!
echo "orchestrator started (pid $LAUNCH_PID) -> $LAUNCH_LOG"

SEED_LOGS=()
for seed in $SEEDS; do
    SEED_LOGS+=("$OUT_DIR/log_sam_novel2_${STUDY}_seed${seed}.txt")
done
tail -F "${SEED_LOGS[@]}"
