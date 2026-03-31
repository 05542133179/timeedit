#!/bin/bash
# ============================================================
# ChronoExpert LoRA 参数扫描 (逐维贪心)
#
# 固定: edit_layer=5, lora_rank=8, model=gpt-j, oracle routing
# GPU:  0, 1, 2 (3卡并行)
# 每个实验: 20 cases
#
# 扫描顺序:
#   1. lr           in [5e-4, 1e-3, 2e-3, 5e-3]
#   2. kl_factor    in [0, 0.03125, 0.0625, 0.125]
#   3. lora_epochs  in [30, 50, 80, 120]
#   4. lora_alpha   in [8, 16, 32]
#
# 用法:
#   bash sweep_lora_params.sh           # 运行全部4轮
#   bash sweep_lora_params.sh 1         # 只跑第1轮 (lr)
#   bash sweep_lora_params.sh 2         # 只跑第2轮 (kl_factor)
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
BASE_OUTPUT="results/sweep_lora_${TIMESTAMP}"

# ==================== 默认值 (用于逐维贪心) ====================
BEST_LR="1e-3"
BEST_KL="0.0625"
BEST_EPOCHS="50"
BEST_ALPHA="16.0"

# 选择运行哪些轮次
RUN_ROUND="${1:-all}"

PROJECT_DIR="/mnt/data/lixudong/code/KE/timeedit/chronoexpert_project"
cd "${PROJECT_DIR}"

mkdir -p "${BASE_OUTPUT}"

# ============================================================
# 工具函数
# ============================================================
run_one() {
    local lr=$1
    local kl=$2
    local epochs=$3
    local alpha=$4
    local tag=$5

    local OUT_DIR="${BASE_OUTPUT}/${tag}"
    echo ""
    echo "============================================================"
    echo "  Experiment: ${tag}"
    echo "  lr=${lr}, kl_factor=${kl}, epochs=${epochs}, alpha=${alpha}"
    echo "  Output: ${OUT_DIR}"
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
        --lr ${lr} \
        --kl_factor ${kl} \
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
    return ${EXIT_CODE}
}

# ============================================================
# Round 1: Sweep Learning Rate
# ============================================================
sweep_lr() {
    echo ""
    echo "########################################################"
    echo "#  Round 1: Sweep Learning Rate"
    echo "#  Fixed: kl=${BEST_KL}, epochs=${BEST_EPOCHS}, alpha=${BEST_ALPHA}"
    echo "########################################################"

    for lr in 5e-4 1e-3 2e-3 5e-3; do
        run_one "${lr}" "${BEST_KL}" "${BEST_EPOCHS}" "${BEST_ALPHA}" "round1_lr${lr}"
    done

    echo ""
    echo "  Round 1 done! Check: ${BASE_OUTPUT}/round1_lr*"
}

# ============================================================
# Round 2: Sweep KL Factor
# ============================================================
sweep_kl() {
    echo ""
    echo "########################################################"
    echo "#  Round 2: Sweep KL Factor"
    echo "#  Fixed: lr=${BEST_LR}, epochs=${BEST_EPOCHS}, alpha=${BEST_ALPHA}"
    echo "########################################################"

    for kl in 0 0.03125 0.0625 0.125; do
        run_one "${BEST_LR}" "${kl}" "${BEST_EPOCHS}" "${BEST_ALPHA}" "round2_kl${kl}"
    done

    echo ""
    echo "  Round 2 done! Check: ${BASE_OUTPUT}/round2_kl*"
}

# ============================================================
# Round 3: Sweep Epochs
# ============================================================
sweep_epochs() {
    echo ""
    echo "########################################################"
    echo "#  Round 3: Sweep LoRA Epochs"
    echo "#  Fixed: lr=${BEST_LR}, kl=${BEST_KL}, alpha=${BEST_ALPHA}"
    echo "########################################################"

    for epochs in 30 50 80 120; do
        run_one "${BEST_LR}" "${BEST_KL}" "${epochs}" "${BEST_ALPHA}" "round3_epochs${epochs}"
    done

    echo ""
    echo "  Round 3 done! Check: ${BASE_OUTPUT}/round3_epochs*"
}

# ============================================================
# Round 4: Sweep Alpha
# ============================================================
sweep_alpha() {
    echo ""
    echo "########################################################"
    echo "#  Round 4: Sweep LoRA Alpha"
    echo "#  Fixed: lr=${BEST_LR}, kl=${BEST_KL}, epochs=${BEST_EPOCHS}"
    echo "########################################################"

    for alpha in 8 16 32; do
        run_one "${BEST_LR}" "${BEST_KL}" "${BEST_EPOCHS}" "${alpha}" "round4_alpha${alpha}"
    done

    echo ""
    echo "  Round 4 done! Check: ${BASE_OUTPUT}/round4_alpha*"
}

# ============================================================
# Main
# ============================================================
echo "============================================================"
echo "  ChronoExpert LoRA Parameter Sweep (Greedy)"
echo "  GPUs: ${GPUS}"
echo "  Model: ${MODEL}"
echo "  Cases: ${MAX_CASES}"
echo "  Output: ${BASE_OUTPUT}"
echo "============================================================"

# Save sweep config
cat > "${BASE_OUTPUT}/sweep_config.json" << SWEEPEOF
{
    "gpus": "${GPUS}",
    "model": "${MODEL}",
    "max_cases": ${MAX_CASES},
    "edit_layer": ${EDIT_LAYER},
    "lora_rank": ${LORA_RANK},
    "variant": "${VARIANT}",
    "routing": "oracle",
    "timestamp": "${TIMESTAMP}",
    "sweep_plan": {
        "round1_lr": ["5e-4", "1e-3", "2e-3", "5e-3"],
        "round2_kl": [0, 0.03125, 0.0625, 0.125],
        "round3_epochs": [30, 50, 80, 120],
        "round4_alpha": [8, 16, 32]
    },
    "defaults": {
        "lr": "${BEST_LR}",
        "kl_factor": "${BEST_KL}",
        "epochs": "${BEST_EPOCHS}",
        "alpha": "${BEST_ALPHA}"
    }
}
SWEEPEOF

case "${RUN_ROUND}" in
    1)     sweep_lr ;;
    2)     sweep_kl ;;
    3)     sweep_epochs ;;
    4)     sweep_alpha ;;
    all)
        sweep_lr
        sweep_kl
        sweep_epochs
        sweep_alpha
        ;;
    *)
        echo "Usage: bash sweep_lora_params.sh [1|2|3|4|all]"
        exit 1 ;;
esac

echo ""
echo "============================================================"
echo "  Sweep finished!"
echo "  Results: ${BASE_OUTPUT}/"
echo "  Check summary.json in each experiment directory."
echo "============================================================"
