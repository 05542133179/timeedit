#!/bin/bash
# ============================================================
# ChronoExpert LoRA 参数扫描 - Phase 2 (Grid Search)
#
# 基于 Phase 1 找到的最优基础参数：
#   - lr = 1e-3
#   - kl_factor = 0.03125
#
# 扫描:
#   - lora_epochs  in [50, 80, 100]
#   - lora_alpha   in [16, 32]
#
# 共 3x2 = 6 个实验
# ============================================================

set -e

# ==================== 固定配置 ====================
GPUS="0,1,2"
VARIANT="lora"
MODEL="gpt-j"
MAX_CASES=20
DATASET="dataset/dataset_sampled_1000.json"
EDIT_LAYER=5
LORA_RANK=8
CONDA_ENV="timeedit"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BASE_OUTPUT="results/sweep_lora_phase2_${TIMESTAMP}"

# 最优基础参数
BEST_LR="1e-3"
BEST_KL="0.03125"

PROJECT_DIR="/mnt/data/lixudong/code/KE/timeedit/chronoexpert_project"
cd "${PROJECT_DIR}"

mkdir -p "${BASE_OUTPUT}"

# ============================================================
# 工具函数
# ============================================================
run_one() {
    local epochs=$1
    local alpha=$2
    local tag="epoch${epochs}_alpha${alpha}"

    local OUT_DIR="${BASE_OUTPUT}/${tag}"
    echo ""
    echo "============================================================"
    echo "  Experiment: ${tag}"
    echo "  lr=${BEST_LR}, kl=${BEST_KL}, epochs=${epochs}, alpha=${alpha}"
    echo "============================================================"

    python run_multigpu.py \
        --gpus ${GPUS} \
        --variant ${VARIANT} \
        --model ${MODEL} \
        --max_cases ${MAX_CASES} \
        --dataset ${DATASET} \
        --edit_layer ${EDIT_LAYER} \
        --lora_rank ${LORA_RANK} \
        --lora_epochs ${epochs} \
        --lr ${BEST_LR} \
        --kl_factor ${BEST_KL} \
        --lora_alpha ${alpha} \
        --oracle \
        --fp16 \
        --conda_env ${CONDA_ENV} \
        --output_dir "${OUT_DIR}"

    local EXIT_CODE=$?
    if [ ${EXIT_CODE} -eq 0 ]; then
        echo "  DONE: ${tag}"
    else
        echo "  FAILED: ${tag} (exit code: ${EXIT_CODE})"
    fi
}

echo "============================================================"
echo "  Phase 2 Parameter Sweep (Grid Search)"
echo "  Output: ${BASE_OUTPUT}"
echo "============================================================"

cat > "${BASE_OUTPUT}/sweep_config.json" << SWEEPEOF
{
    "base_lr": "${BEST_LR}",
    "base_kl": "${BEST_KL}",
    "epochs_grid": [50, 80, 100, 120],
    "alpha_grid": [16, 32, 64]
}
SWEEPEOF

# 全组合网格搜索
for ep in 50 80 100 120; do
    for al in 16 32 64; do
        run_one "${ep}" "${al}"
    done
done

echo ""
echo "============================================================"
echo "  Phase 2 Sweep finished!"
echo "  Results: ${BASE_OUTPUT}/"
echo "============================================================"
