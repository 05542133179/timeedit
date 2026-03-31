#!/bin/bash
# ============================================================
# ChronoExpert 实验运行脚本
# CKE-Inspired Conflict-Aware Temporal Knowledge Editing
#
# 用法:
#   bash run_chronoexpert.sh                        # 默认: 两种变体都跑, 20 cases, GPU 5
#   bash run_chronoexpert.sh rome                   # 只跑 ROME Expert
#   bash run_chronoexpert.sh lora                   # 只跑 LoRA Expert  
#   bash run_chronoexpert.sh both 50                # 两种都跑, 50 cases
#   bash run_chronoexpert.sh lora 20 5 oracle       # LoRA + Oracle路由 (上界测试)
# ============================================================

# 配置
VARIANT="${1:-both}"     # rome / lora / both
MAX_CASES="${2:-20}"
GPU="${3:-5}"
ORACLE_FLAG=""
if [ "${4}" = "oracle" ]; then
    ORACLE_FLAG="--oracle"
fi
CONDA_ENV="timeedit"
EDIT_LAYER=5
LORA_RANK=8
LORA_EPOCHS=50
ROME_STEPS=50

cd /mnt/data/lixudong/code/KE/timeedit

echo "=================================================="
echo " ChronoExpert 实验"
echo " 变体: ${VARIANT}"
echo " Cases: ${MAX_CASES}"
echo " GPU: ${GPU}"
echo " Oracle: ${4:-no}"
echo " 编辑层: ${EDIT_LAYER}"
echo " 环境: ${CONDA_ENV}"
echo "=================================================="

CUDA_VISIBLE_DEVICES=${GPU} conda run --no-capture-output -n ${CONDA_ENV} \
    python run_chronoexpert.py \
    --variant ${VARIANT} \
    --max_cases ${MAX_CASES} \
    --edit_layer ${EDIT_LAYER} \
    --lora_rank ${LORA_RANK} \
    --lora_epochs ${LORA_EPOCHS} \
    --rome_steps ${ROME_STEPS} \
    --output_dir chronoexpert_results \
    ${ORACLE_FLAG}

echo ""
echo "完成! 结果保存在 chronoexpert_results/"
