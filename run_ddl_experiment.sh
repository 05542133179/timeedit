#!/bin/bash
# 验证 DDL (Disentangled Dual-LoRA) 的性能
# 使用 Oracle 路由以单纯验证 DDL 解决 Task Interference 的效果

CUDA_VISIBLE_DEVICES=3 python run_chronoexpert.py \
    --variant ddl \
    --oracle \
    --max_cases 20 \
    --dataset dataset/dataset_sampled_1000.json \
    --output_dir results/experiment_ddl_oracle
