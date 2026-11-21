cd ~
cd KhoaVM
source khoa-env/bin/activate
cd y_DG
LOG_FILE="log.txt"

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

# ========== YOLOv8 (vendored autogyro/yolo-V8, 8.0.8) ==========
# Full matrix: default sizes (n,s) x 3 seeds (42,0,100) x 3 sources -> logs_results/results_yolo.json
# Use --sizes m,l,x or --sizes n,s,m,l,x to override the default set.
# nohup python3 -u -m yolo.main > logs_results/log_yolo.txt 2>&1 &
#
# Smoke: first configured size (n), seed 42, all sources, 1 epoch -> logs_results/results_yolo_smoke.json
# nohup python3 -u -m yolo.main --smoke > logs_results/log_yolo_smoke.txt 2>&1 &

# ========== DSR-SAM2 ab2 ablation — OUT-OF-DOMAIN (completed; kept for reference) ==========
# 8 variants x all 3 sources x one seed per process, MANUAL box prompts.
# Uncomment this block (and comment the in-domain block below) to re-run it.
# OUT_DIR="logs_results"
# mkdir -p "$OUT_DIR"
# ABL_TAG="dsr_sam2_manual_ablation"
# for SEED in 42 0 100; do
#     setsid nohup env \
#         CUDA_DEVICE=cuda:2 \
#         PYTHONHASHSEED="$SEED" \
#         SOTA_SEEDS="$SEED" \
#         SOTA_PROMPT_METHOD="gt" \
#         SOTA_PROMPT_TAG="manual" \
#         SOTA_WEIGHT_PREFIX="dsr_sam2_manual_ablation_overwrite" \
#         SOTA_WEIGHT_SUFFIX="_seed${SEED}" \
#         SOTA_LOG_FILE="${OUT_DIR}/log_${ABL_TAG}_seed${SEED}.txt" \
#         SOTA_RESULTS_FILE="${OUT_DIR}/results_${ABL_TAG}_seed${SEED}.json" \
#         python3 -u -m DG.sota.run_sota \
#         < /dev/null > "${OUT_DIR}/log_${ABL_TAG}_seed${SEED}.txt" 2>&1 &
# done

# ========== DSR-SAM2 ab2 ablation — IN-DOMAIN, 3 parallel processes ==========
# 8 variants x all 3 sources x one seed per process; train and test on the
# SAME source domain (source train/val -> source test).
# MANUAL box prompts (box_coords/box_coords.json, prompt_method='gt').
# Each process writes its own log, results file and checkpoint:
#   logs_results/log_dsr_sam2_manual_indomain_ablation_seed<seed>.txt
#   logs_results/results_dsr_sam2_manual_indomain_ablation_seed<seed>.json
#   weights/dsr_sam2/vit_b_dsr_sam2_manual_indomain_ablation_overwrite_seed<seed>_best.pth
# Result names use the suffix _manual_indomain_seed<seed> and t_<source>.
# All three run on physical GPU 2 (CUDA_DEVICE=cuda:2). If the GPU runs out
# of memory, lower 'batch_size' in DG/dsr_sam2/main.py or run the seeds
# sequentially instead.
# Disabled while the SAM-novel1 Tier-1 curated run is active.
# OUT_DIR="logs_results"
# mkdir -p "$OUT_DIR"
# ABL_TAG="dsr_sam2_manual_indomain_ablation"
# for SEED in 42 0 100; do
#     setsid nohup env \
#         CUDA_DEVICE=cuda:2 \
#         PYTHONHASHSEED="$SEED" \
#         SOTA_SEEDS="$SEED" \
#         SOTA_PROMPT_METHOD="gt" \
#         SOTA_PROMPT_TAG="manual_indomain" \
#         SOTA_WEIGHT_PREFIX="dsr_sam2_manual_indomain_ablation_overwrite" \
#         SOTA_WEIGHT_SUFFIX="_seed${SEED}" \
#         SOTA_LOG_FILE="${OUT_DIR}/log_${ABL_TAG}_seed${SEED}.txt" \
#         SOTA_RESULTS_FILE="${OUT_DIR}/results_${ABL_TAG}_seed${SEED}.json" \
#         python3 -u -m DG.sota.run_sota --study dsr_sam2_ablation_indomain \
#         < /dev/null > "${OUT_DIR}/log_${ABL_TAG}_seed${SEED}.txt" 2>&1 &
# done
#
# # Each run is in its own session (setsid), so Ctrl-C here only stops the tail.
# if [ "${TAIL_LOGS:-1}" = "1" ]; then
#     echo "Tailing per-seed logs (Ctrl-C stops tailing, not the runs)"
#     tail -f "${OUT_DIR}/log_${ABL_TAG}_seed42.txt" \
#             "${OUT_DIR}/log_${ABL_TAG}_seed0.txt" \
#             "${OUT_DIR}/log_${ABL_TAG}_seed100.txt"
# else
#     echo "Launched in background. Logs: ${OUT_DIR}/log_${ABL_TAG}_seed*.txt"
# fi

# ========== DG SAM-novel2 (SAM + LoRA r=8 + MBPFMoE + FA) ==========
# Phase 1: hyperparameter grid (prefix hyper_).  All cases use MBPFMoE + FA,
# lmd_imp=0.1, lmd_load=0.1.  Grid axes:
#   filter_mode : neglect, select (default select)
#   num_experts : 8, 12, 16
#   filter_type : ideal, butterworth, gaussian (default gaussian)
#   -> 2 x 3 x 3 = 18 cases per seed, both combos, all 3 sources.
#
# Phase 2: pick the best case by mean OOD test Dice across the 3 seeds.
#
# Phase 3: ablation (prefix ablation_), using the winning hyperparameters:
#   ablation_sam_lora, ablation_moe_fa_limp_lload, ablation_moe_fa_limp_only,
#   ablation_moe_fa_lload_only, ablation_moe_fa_no_aux.
#
# 3 seed processes per phase.  Each seed writes ONE log + ONE results file per
# phase, and ONE weight file total (overwritten after every case/source):
#   logs_results/log_sam_novel2_hyper_seed<seed>.txt
#   logs_results/results_sam_novel2_hyper_seed<seed>.json
#   logs_results/log_sam_novel2_ablation_seed<seed>.txt
#   logs_results/results_sam_novel2_ablation_seed<seed>.json
#   logs_results/sam_novel2_hyper_best.json
#   weights/sam_novel2/sam_novel2_seed<seed>_s_<source>_t_all_<case>_best.pth
#
OUT_DIR="logs_results"
mkdir -p "$OUT_DIR"
setsid nohup env \
    PYTHONHASHSEED=42 \
    PROMPT_METHOD="gt" \
    python3 -u -m DG.sam_novel2.run_studies \
    < /dev/null > "${OUT_DIR}/log_sam_novel2_studies.txt" 2>&1 &

# The orchestrator is in its own session, so Ctrl-C here only stops the tail.
if [ "${TAIL_LOGS:-1}" = "1" ]; then
    echo "Tailing SAM-novel2 orchestration log (Ctrl-C stops tailing, not the runs)"
    tail -f "${OUT_DIR}/log_sam_novel2_studies.txt"
else
    echo "Launched SAM-novel2 hyperparameter + ablation studies."
    echo "Orchestration log: ${OUT_DIR}/log_sam_novel2_studies.txt"
fi
