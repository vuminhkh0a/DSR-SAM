#!/usr/bin/env bash
# =============================================================================
# SOTA benchmark launcher: 3 seeds -> 3 result files + 3 log files.
#
# ONE phase per seed: `DG.sota.run_sota --study none` runs every method on
# BOTH combos, in this order per combo:
#   zero_shot       : medsam, sammed2d, ultrasam
#   unet_based      : unet, dualnormalization, mi_segnet, maxstyle
#   prompt_free_sam : transsam, cosam, nora, dapsam, sammed, desam  (no GT box)
#   other           : masam, samus, sr_sam, bussam, medsa            (GT box)
#   sam_novel2      : combo-aware run (in-domain + 2 OOD per source)
#
# Combos: ovarian (OTU, OVATUS, USOVA) -> breast (BUS_UC, BUSBRA, BUSI_WHU).
#
# Artifacts per seed <seed> in {42, 0, 100}:
#   logs_results/log_seed<seed>.txt
#   logs_results/results_seed<seed>.json
#
# Settings: EPOCHS defaults to 100, PATIENCE to 20 (override with EPOCHS=/PATIENCE=).
# Seeds run in PARALLEL by default, one per GPU from DEVICES
# (default: cuda:3,cuda:2,cuda:0). Set PARALLEL=0 for sequential,
# or DEVICES="cuda:3" to force all seeds onto one GPU.
#
# Launch: each seed is started with `nohup ... &` (same pattern as
# ICCR-Net/run.sh), so it survives closing the terminal, VS Code or the SSH
# session, and keeps running after you turn your computer off.
# The script then follows the three seed logs: Ctrl-C stops only that tail,
# the runs keep going.
# Follow: tail -F logs_results/log_seed42.txt logs_results/log_seed0.txt \
#                  logs_results/log_seed100.txt
# Stop  : pkill -f 'DG[.]sota[.]run_sota'
# =============================================================================
set -u

# Requested fixed entry point.
cd
cd /mnt/nvme0/home/utbt/KhoaVM/y_DG

# Resolve the project directory from THIS script, not from the caller's cwd.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || { echo "ERROR: cannot cd to $SCRIPT_DIR"; exit 1; }
source ~/KhoaVM/khoa-env/bin/activate
export PYTHONWARNINGS=ignore
# .env's CUDA_DEVICE is a PHYSICAL id; do not let the caller mask it.
unset CUDA_VISIBLE_DEVICES

SEEDS="${SEEDS:-42 0 100}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
PARALLEL="${PARALLEL:-1}"
DEVICES="${DEVICES:-cuda:3,cuda:2,cuda:0}"
# Reduce allocator fragmentation on long runs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
COMBOS="${COMBOS:-ovarian,breast}"

# Absolute output paths so parallel subshells never depend on cwd.
OUT="${OUT:-logs_results}"
case "$OUT" in /*) ;; *) OUT="$SCRIPT_DIR/$OUT" ;; esac
WEIGHTS="$SCRIPT_DIR/weights"
if ! mkdir -p "$OUT" "$WEIGHTS/sam_novel2"; then
    echo "ERROR: cannot create $OUT or $WEIGHTS/sam_novel2"
    echo "       user=$(id -un) dir=$SCRIPT_DIR"
    echo "       fix permissions: chmod -R u+rwX,g+rwX \"$SCRIPT_DIR/logs_results\" \"$WEIGHTS\""
    exit 1
fi
if [ ! -w "$OUT" ]; then
    echo "ERROR: $OUT is not writable by $(id -un)"
    exit 1
fi
echo "project: $SCRIPT_DIR"
echo "logs   : $OUT"

run_seed() {
    local seed="$1"
    local device="$2"
    local log="$OUT/log_seed${seed}.txt"
    local res="$OUT/results_seed${seed}.json"

    export CUDA_DEVICE="$device"
    export SEED="$seed"
    export PYTHONHASHSEED="$seed"

    export SOTA_SEEDS="$seed"
    export SOTA_EPOCHS="$EPOCHS"
    export SOTA_PATIENCE="$PATIENCE"
    export SOTA_COMBOS="$COMBOS"
    export SOTA_PROMPT_METHOD="gt"
    export SOTA_PROMPT_TAG="manual"
    export SOTA_LOG_FILE="$log"
    export SOTA_RESULTS_FILE="$res"
    export SAM_NOVEL2_RESULTS_FILE="$res"

    # Same launch pattern as ICCR-Net/run.sh: nohup + `&` detaches the run from
    # this shell, so SIGHUP from a closed terminal / SSH session does not kill
    # it. stdin is /dev/null, output goes to this seed's own log file.
    touch "$log"
    nohup python3 -u -m DG.sota.run_sota --study none < /dev/null >> "$log" 2>&1 &
    LAST_PID=$!
    echo "[seed $seed] started (device $device, pid $LAST_PID) -> $log"
}

# Split the device list into an array.
IFS=',' read -r -a DEV_ARRAY <<< "$DEVICES"
if [ "${#DEV_ARRAY[@]}" -eq 0 ]; then
    DEV_ARRAY=("cuda:3")
fi

if [ "$PARALLEL" = "1" ]; then
    i=0
    for seed in $SEEDS; do
        dev="${DEV_ARRAY[$((i % ${#DEV_ARRAY[@]}))]}"
        run_seed "$seed" "$dev"
        i=$((i + 1))
    done
else
    for seed in $SEEDS; do
        run_seed "$seed" "${DEV_ARRAY[0]}"
        if wait "$LAST_PID"; then
            echo "[seed $seed] done -> $OUT/results_seed${seed}.json"
        else
            echo "[seed $seed] FAILED (exit $?) -> $OUT/log_seed${seed}.txt"
        fi
    done
fi

# Follow the three seed logs (one file per seed), like ICCR-Net's `tail -f`.
# Ctrl-C stops only this tail; the runs keep going in the background.
SEED_LOGS=()
for seed in $SEEDS; do
    SEED_LOGS+=("$OUT/log_seed${seed}.txt")
done
tail -F "${SEED_LOGS[@]}"
