cd ~
cd KhoaVM
source khoa-env/bin/activate
cd y_DG
LOG_FILE="logs_results/log.txt"

# Silence EVERY Python warning (torch/CUDA/determinism, FutureWarning, ...).
# Must be set before the interpreter starts; utils/seed.py's
# Y_DG_SUPPRESS_WARNINGS only covers the determinism/CUDA subset at runtime.
export PYTHONWARNINGS=ignore

# Phase 1 (reproducibility): PYTHONHASHSEED must be set before the interpreter
# starts (setting it inside utils/seed.py is too late to take effect).
export PYTHONHASHSEED=42


# ========== DG UNet (plain milesial baseline) ==========
# nohup python3 -m DG.unet.main > "$LOG_FILE" 2>&1 &

# ========== DG DualNormalization (CVPR 2022, style augmentation + dual normalization) ==========
# nohup python3 -m DG.dualnormalization.main > "$LOG_FILE" 2>&1 &

# ========== DG MI-SegNet (mutual information based segmentation) ==========
# nohup python3 -m DG.mi_segnet.main > "$LOG_FILE" 2>&1 &

# ========== DG MaxStyle (MICCAI 2022, adversarial style composition) ==========
# nohup python3 -m DG.maxstyle.main > "$LOG_FILE" 2>&1 &

# ========== DG DeSAM (MICCAI 2024, decoupled SAM for generalizable segmentation) ==========
# nohup python3 -m DG.desam.main > "$LOG_FILE" 2>&1 &

# ========== DG MA-SAM (modality-agnostic SAM adaptation) ==========
# nohup python3 -m DG.masam.main > "$LOG_FILE" 2>&1 &

# ========== DG SR-SAM (subspace regularization for DG of SAM) ==========
# nohup python3 -m DG.sr_sam.main > "$LOG_FILE" 2>&1 &

# ========== DG DSR-SAM (dual subspace regularization SAM) ==========
# nohup python3 -m DG.dsr_sam.main > "$LOG_FILE" 2>&1 &

# ========== DG DSR-SAM Hyperparameter Analysis (main_h) ==========
# nohup python3 -u -m DG.dsr_sam.main_h > "$LOG_FILE" 2>&1 &

# ========== DG DSR-SAM Ablation Study (main_a) ==========
# nohup python3 -u -m DG.dsr_sam.main_a > "$LOG_FILE" 2>&1 &

# ========== DG DSR-SAM2 (dual-branch ViT + ResNet18 CNN, CKA CBA) ==========
# nohup python3 -m DG.dsr_sam2.main > "$LOG_FILE" 2>&1 &

# ========== DG SAM-novel1 (SAM+LoRA r=16 + ResNet18 dual branch + 4 CAMs) ==========
# 3 processes = 3 seeds (42, 0, 100). Each process runs all 3 sources
# (OTU, OVATUS, USOVA) sequentially and tests in-domain first, then the two
# out-of-domain targets. Mask decoder outputs 256x256 via MA-SAM-style
# progressive upsampling. Per-process artifacts:
#   logs_results/log_sam_novel1_r18_r16_x16_seed<seed>.txt
#   logs_results/results_sam_novel1_r18_r16_x16_seed<seed>.json
#   weights/sam_novel1/vit_b_sam_novel1_r18_r16_x16_s_<source>_seed<seed>_best.pth
# Manual GT boxes (PROMPT_METHOD=gt) by default.
#
# OUT_DIR="logs_results"
# mkdir -p "$OUT_DIR"
# TAG="sam_novel1_r18_r16_x16"
# for SEED in 42 0 100; do
#     setsid nohup env \
#         PYTHONHASHSEED="$SEED" \
#         SEED="$SEED" \
#         PROMPT_METHOD="gt" \
#         SAM_NOVEL1_RESULT_SUFFIX="_seed${SEED}" \
#         SAM_NOVEL1_RESULTS_FILE="${OUT_DIR}/results_${TAG}_seed${SEED}.json" \
#         SAM_NOVEL1_WEIGHT_SUFFIX="_seed${SEED}" \
#         python3 -u -m DG.sam_novel1.main \
#         < /dev/null > "${OUT_DIR}/log_${TAG}_seed${SEED}.txt" 2>&1 &
# done

# ========== DG SAM-novel1 Tier-1 ablation (main_a) — CURATED 7 ==========
# Active run: 3 processes = 3 seeds (42, 0, 100). Each process runs all 3
# sources and exactly the 7 curated Tier-1 cases, testing in-domain first.
# SAM_NOVEL1_GRID is pinned to "curated"; SAM_NOVEL1_CASES is cleared so an
# exported subset filter does not reduce the 7 cases.
# LFM is studied only as ON/OFF; its internal CSFM is fixed ON when LFM is ON.
# Disk policy: ONE shared checkpoint per seed process, overwritten after every
# case:
#   weights/sam_novel1/analysis/vit_b_ablation_r18_r16_x16_seed<seed>_best.pth
# Results are per seed and per case:
#   logs_results/results_sam_novel1_r18_r16_x16_ablation_seed<seed>.json
# CUDA_DEVICE comes from y_DG/.env (utils/env.py). If CUDA_VISIBLE_DEVICES
# masks that physical GPU, unset it (or expose the GPU), e.g.:
#   unset CUDA_VISIBLE_DEVICES
# OUT_DIR="logs_results"
# mkdir -p "$OUT_DIR"
# TAG="sam_novel1_r18_r16_x16_ablation"
# for SEED in 42 0 100; do
#     setsid nohup env \
#         PYTHONHASHSEED="$SEED" \
#         SEED="$SEED" \
#         SAM_NOVEL1_GRID="curated" \
#         SAM_NOVEL1_CASES="" \
#         PROMPT_METHOD="gt" \
#         SAM_NOVEL1_RESULT_SUFFIX="_seed${SEED}" \
#         SAM_NOVEL1_RESULTS_FILE="${OUT_DIR}/results_${TAG}_seed${SEED}.json" \
#         python3 -u -m DG.sam_novel1.main_a \
#         < /dev/null > "${OUT_DIR}/log_${TAG}_seed${SEED}.txt" 2>&1 &
# done
#
# # Each run is in its own session (setsid), so Ctrl-C here only stops the tail.
# if [ "${TAIL_LOGS:-1}" = "1" ]; then
#     echo "Tailing curated SAM-novel1 ablation logs (Ctrl-C stops tailing, not the runs)"
#     tail -f "${OUT_DIR}/log_${TAG}_seed42.txt" \
#             "${OUT_DIR}/log_${TAG}_seed0.txt" \
#             "${OUT_DIR}/log_${TAG}_seed100.txt"
# else
#     echo "Launched curated SAM-novel1 ablation in background. Logs: ${OUT_DIR}/log_${TAG}_seed*.txt"
# fi

# ========== DG SAMMed (leveraging SAM for single-source DG) ==========
# nohup python3 -m DG.sammed.main > "$LOG_FILE" 2>&1 &

# ========== DG SAMUS (adapting SAM for ultrasound image segmentation) ==========
# nohup python3 -m DG.samus.main > "$LOG_FILE" 2>&1 &

# ========== DG DAPSAM (domain-adaptive prompt for SAM) ==========
# nohup python3 -m DG.dapsam.main > "$LOG_FILE" 2>&1 &

# ========== DG CoSAM (self-correcting SAM) ==========
# nohup python3 -m DG.cosam.main > "$LOG_FILE" 2>&1 &

# ========== DG MedSA (medical SAM adapter) ==========
# nohup python3 -m DG.medsa.main > "$LOG_FILE" 2>&1 &

# ========== DG BUSSAM (breast ultrasound SAM adapter) ==========
# nohup python3 -m DG.bussam.main > "$LOG_FILE" 2>&1 &

# ========== DG Trans-SAM (transfer SAM with PEFT) ==========
# nohup python3 -m DG.transsam.main > "$LOG_FILE" 2>&1 &

# ========== DG Nora (noise-robust tuning of SAM) ==========
# nohup python3 -m DG.nora.main > "$LOG_FILE" 2>&1 &

# ========== DG MedSAM (official checkpoint, test-only) ==========
# nohup python3 -m DG.medsam.main > "$LOG_FILE" 2>&1 &

# ========== DG SAM-Med2D (official checkpoint, test-only) ==========
# nohup python3 -m DG.sammed2d.main > "$LOG_FILE" 2>&1 &

# ========== DG UltraSAM (official checkpoint, test-only) ==========
# nohup python3 -m DG.ultrasam.main > "$LOG_FILE" 2>&1 &


# ========== DG SAM-novel2 (SAM + LoRA r=8 + MBPFMoE + FA) ==========
# Training: epochs=100, patience=20, AdamW.
# Hyper grid: 1 baseline + 5 x 5 modules-on = 26 cases per seed.
#   case 1      : hyper_sam_lora (SAM + LoRA baseline, no MBPFMoE/FA)
#   num_experts : 8, 16, 24, 32, 40
#   top_k       : 1, 2, 3, 4, 5
#   fixed       : select, gaussian, lmd_imp=0.0, lmd_load=0.0
# Combo order: breast first (BUS_UC/BUSBRA/BUSI_WHU), then ovarian.
# Phase 2: best case by mean OOD test Dice across 3 seeds (baseline included).
# 3 seeds (42, 0, 100): one log + one results file per seed,
# and one weight file per seed (overwritten after every case/source).
#
# utils/env.py treats CUDA_DEVICE as a PHYSICAL GPU id. If the shell masks
# GPUs with CUDA_VISIBLE_DEVICES, unset it or .env's CUDA_DEVICE is unreachable.
unset CUDA_VISIBLE_DEVICES
# Default: all 3 seeds run in PARALLEL on .env's single CUDA_DEVICE, each
# writing its own results/log/weight files. Set SAM_NOVEL2_PARALLEL=0 to run
# them one at a time. Optional: one seed per GPU instead of sharing one:
# export SAM_NOVEL2_DEVICES="cuda:3,cuda:2,cuda:1"
OUT_DIR="logs_results"
mkdir -p "$OUT_DIR"
setsid nohup env \
    PYTHONHASHSEED=42 \
    PROMPT_METHOD="gt" \
    SAM_NOVEL2_EPOCHS=100 \
    SAM_NOVEL2_COMBOS="breast,ovarian" \
    SAM_NOVEL2_PARALLEL=1 \
    python3 -u -m DG.sam_novel2.run_studies \
    < /dev/null > "${OUT_DIR}/log_sam_novel2_studies.txt" 2>&1 &

# The orchestrator is in its own session, so Ctrl-C here only stops the tail.
if [ "${TAIL_LOGS:-1}" = "1" ]; then
    echo "Tailing SAM-novel2 orchestration log (Ctrl-C stops tailing, not the runs)"
    tail -f "${OUT_DIR}/log_sam_novel2_studies.txt"
else
    echo "Launched SAM-novel2 hyperparameter study."
    echo "Orchestration log: ${OUT_DIR}/log_sam_novel2_studies.txt"
fi
