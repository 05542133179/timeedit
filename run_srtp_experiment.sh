#!/bin/bash
# 验证 SRTP (Self-Routing via Temporal Probing) 与 DDL 结合的性能
# 用 LLM 自身隐藏状态做路由，替代 Oracle 和 DeBERTa

CUDA_VISIBLE_DEVICES=3 python run_chronoexpert.py \
    --variant ddl \
    --self_router \
    --max_cases 20 \
    --dataset dataset/dataset_sampled_1000.json \
    --output_dir results/experiment_ddl_srtp
