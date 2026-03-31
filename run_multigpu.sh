#!/bin/bash
# ============================================================
# ChronoExpert 多 GPU 并行实验运行脚本
#
# 用法:
#   bash run_multigpu.sh                              # 默认配置
#   bash run_multigpu.sh --gpus 0,1,2,3               # 指定 GPU
#   bash run_multigpu.sh --variant rome --oracle       # ROME + Oracle
#   bash run_multigpu.sh --learned_router router_model/best  # DeBERTa 路由
# ============================================================

# ==================== 默认配置 ====================
GPUS="0,1"                    # 使用的 GPU ID，逗号分隔
VARIANT="lora"                    # rome / lora
MODEL="gpt-j"                     # 模型名 (llama2-chat-7b / llama2-7b / gpt-j)
MAX_CASES=1000                    # 总 case 数
DATASET="dataset/dataset_sampled_1000.json"  # 数据集路径
EDIT_LAYER=5                      # 编辑层
LORA_RANK=8                       # LoRA 秩
LORA_EPOCHS=50                    # LoRA 训练轮数
ROME_STEPS=50                     # ROME 优化步数
CONDA_ENV="timeedit"              # conda 环境名
FP16="--fp16"                     # 半精度 (去掉则用 fp32)
ORACLE=""                         # 设为 "--oracle" 启用 oracle 路由
LEARNED_ROUTER=""                 # 设为 "router_model/best" 启用 DeBERTa 路由

# ==================== 结果保存路径 ====================
# 格式: results/<variant>_<model>_L<layer>_R<rank>_<routing>_<timestamp>
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
ROUTING_TAG="heuristic"

# ==================== 解析命令行参数 ====================
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)          GPUS="$2";          shift 2 ;;
        --variant)       VARIANT="$2";       shift 2 ;;
        --model)         MODEL="$2";         shift 2 ;;
        --max_cases)     MAX_CASES="$2";     shift 2 ;;
        --dataset)       DATASET="$2";       shift 2 ;;
        --edit_layer)    EDIT_LAYER="$2";    shift 2 ;;
        --lora_rank)     LORA_RANK="$2";     shift 2 ;;
        --lora_epochs)   LORA_EPOCHS="$2";   shift 2 ;;
        --rome_steps)    ROME_STEPS="$2";    shift 2 ;;
        --conda_env)     CONDA_ENV="$2";     shift 2 ;;
        --oracle)        ORACLE="--oracle";  ROUTING_TAG="oracle";  shift ;;
        --learned_router)
            LEARNED_ROUTER="$2"
            ROUTING_TAG="deberta"
            shift 2 ;;
        --no_fp16)       FP16="";            shift ;;
        -h|--help)
            echo "用法: bash run_multigpu.sh [OPTIONS]"
            echo ""
            echo "选项:"
            echo "  --gpus GPU_IDS         GPU ID，逗号分隔 (默认: 0,1,2,3)"
            echo "  --variant VARIANT      rome 或 lora (默认: lora)"
            echo "  --model MODEL          模型名 (默认: llama2-chat-7b)"
            echo "  --max_cases N          总 case 数 (默认: 1000)"
            echo "  --dataset PATH         数据集路径"
            echo "  --edit_layer N         编辑层 (默认: 5)"
            echo "  --lora_rank N          LoRA 秩 (默认: 8)"
            echo "  --lora_epochs N        LoRA 训练轮数 (默认: 50)"
            echo "  --rome_steps N         ROME 优化步数 (默认: 50)"
            echo "  --conda_env ENV        conda 环境名 (默认: timeedit)"
            echo "  --oracle               使用 oracle 路由 (上界)"
            echo "  --learned_router PATH  使用 DeBERTa 路由器"
            echo "  --no_fp16              禁用半精度"
            echo "  -h, --help             显示帮助"
            exit 0 ;;
        *)
            echo "未知参数: $1"
            exit 1 ;;
    esac
done

# 构造输出目录
OUTPUT_DIR="results/${VARIANT}_${MODEL}_L${EDIT_LAYER}_R${LORA_RANK}_${ROUTING_TAG}_n${MAX_CASES}_${TIMESTAMP}"

# 计算 GPU 数量
IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
N_GPUS=${#GPU_ARRAY[@]}

# ==================== 打印配置 ====================
echo "============================================================"
echo "  ChronoExpert 多 GPU 并行实验"
echo "============================================================"
echo "  GPUs:          ${GPUS} (${N_GPUS} 卡)"
echo "  变体:          ${VARIANT}"
echo "  模型:          ${MODEL}"
echo "  总 Cases:      ${MAX_CASES}"
echo "  数据集:        ${DATASET}"
echo "  编辑层:        ${EDIT_LAYER}"
echo "  LoRA Rank:     ${LORA_RANK}"
echo "  LoRA Epochs:   ${LORA_EPOCHS}"
echo "  ROME Steps:    ${ROME_STEPS}"
echo "  路由模式:      ${ROUTING_TAG}"
echo "  FP16:          $([ -n \"${FP16}\" ] && echo '是' || echo '否')"
echo "  Conda 环境:    ${CONDA_ENV}"
echo "  结果保存:      ${OUTPUT_DIR}"
echo "============================================================"

# ==================== 创建输出目录 ====================
mkdir -p "${OUTPUT_DIR}/logs"

# 保存本次实验配置
cat > "${OUTPUT_DIR}/config.json" << EOF
{
    "gpus": "${GPUS}",
    "n_gpus": ${N_GPUS},
    "variant": "${VARIANT}",
    "model": "${MODEL}",
    "max_cases": ${MAX_CASES},
    "dataset": "${DATASET}",
    "edit_layer": ${EDIT_LAYER},
    "lora_rank": ${LORA_RANK},
    "lora_epochs": ${LORA_EPOCHS},
    "rome_steps": ${ROME_STEPS},
    "routing": "${ROUTING_TAG}",
    "fp16": $([ -n "${FP16}" ] && echo 'true' || echo 'false'),
    "conda_env": "${CONDA_ENV}",
    "output_dir": "${OUTPUT_DIR}",
    "timestamp": "${TIMESTAMP}",
    "command": "$0 $@"
}
EOF

echo ""
echo "配置已保存到 ${OUTPUT_DIR}/config.json"
echo ""

# ==================== 构造并运行命令 ====================
CMD="python run_multigpu.py \
    --gpus ${GPUS} \
    --variant ${VARIANT} \
    --model ${MODEL} \
    --max_cases ${MAX_CASES} \
    --dataset ${DATASET} \
    --output_dir ${OUTPUT_DIR} \
    --edit_layer ${EDIT_LAYER} \
    --lora_rank ${LORA_RANK} \
    --lora_epochs ${LORA_EPOCHS} \
    --rome_steps ${ROME_STEPS} \
    --conda_env ${CONDA_ENV} \
    ${FP16}"

# 添加路由参数
if [ -n "${ORACLE}" ]; then
    CMD="${CMD} ${ORACLE}"
fi
if [ -n "${LEARNED_ROUTER}" ]; then
    CMD="${CMD} --learned_router ${LEARNED_ROUTER}"
fi

echo "运行命令:"
echo "  ${CMD}"
echo ""

# 切换到项目目录
cd /mnt/data/lixudong/code/KE/timeedit/chronoexpert_project

# 执行
eval ${CMD}
EXIT_CODE=$?

# ==================== 完成 ====================
echo ""
echo "============================================================"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "  ✅ 实验完成!"
else
    echo "  ❌ 实验失败 (exit code: ${EXIT_CODE})"
fi
echo "  结果保存在: ${OUTPUT_DIR}/"
echo "  日志目录:   ${OUTPUT_DIR}/logs/"
echo "============================================================"

exit ${EXIT_CODE}
