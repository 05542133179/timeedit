#!/bin/bash
# 依次运行 DDL 和 SRTP 实验，避免同时在 GPU3 导致 OOM

echo "=========================================="
echo "Running DDL Experiment (Oracle Router)"
echo "=========================================="
./run_ddl_experiment.sh

echo "=========================================="
echo "Running SRTP Experiment (Self Router)"
echo "=========================================="
./run_srtp_experiment.sh

echo "All done!"
