#!/usr/bin/env python3
"""
多卡并行评估 ChronoExpert
工作原理:
  1. 将 N 个 case 均匀分配到 K 张 GPU
  2. 每张 GPU 启动独立子进程, 各自加载模型 + 处理分片
"""
import os
import sys
import time
import argparse
import subprocess

def split_cases(total, n_gpus):
    base = total // n_gpus
    remainder = total % n_gpus
    shards = []
    offset = 0
    for i in range(n_gpus):
        count = base + (1 if i < remainder else 0)
        shards.append((offset, count))
        offset += count
    return shards

def build_shard_cmd(args, shard_offset, shard_count, shard_id):
    cmd = [
        "conda", "run", "--no-capture-output", "-n", args.conda_env, "python", "run_chronoexpert.py",
        "--variant", args.variant,
        "--model", args.model,
        "--max_cases", str(shard_count),
        "--dataset", args.dataset,
        "--output_dir", args.output_dir,
        "--edit_layer", str(args.edit_layer),
        "--lora_rank", str(args.lora_rank),
        "--lora_epochs", str(args.lora_epochs),
        "--rome_steps", str(args.rome_steps),
        "--lr", str(args.lr),
        "--kl_factor", str(args.kl_factor),
        "--lora_alpha", str(args.lora_alpha),
    ]
    if args.fp16:
        cmd.append("--fp16")
    if args.oracle:
        cmd.append("--oracle")
    if args.learned_router:
        cmd.extend(["--learned_router", args.learned_router])
    cmd.extend(["--case_offset", str(shard_offset)])
    cmd.extend(["--shard_id", str(shard_id)])
    return cmd

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU ChronoExpert Evaluation")
    parser.add_argument("--gpus", type=str, required=True, help="Comma-separated GPU IDs")
    parser.add_argument("--variant", type=str, default="lora", choices=["rome", "lora"])
    parser.add_argument("--model", type=str, default="llama2-chat-7b")
    parser.add_argument("--max_cases", type=int, default=1000)
    parser.add_argument("--dataset", type=str, default="dataset/dataset_sampled_1000.json")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--edit_layer", type=int, default=5)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_epochs", type=int, default=50)
    parser.add_argument("--rome_steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl_factor", type=float, default=0.0625)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--oracle", action="store_true", default=False)
    parser.add_argument("--learned_router", type=str, default=None)
    parser.add_argument("--conda_env", type=str, default="timeedit")
    args = parser.parse_args()

    gpu_ids = [g.strip() for g in args.gpus.split(",")]
    n_gpus = len(gpu_ids)

    print("=" * 70)
    print(f"Multi-GPU ChronoExpert Dispatcher — {n_gpus} GPUs: [{args.gpus}]")
    print("=" * 70)
    
    shards = split_cases(args.max_cases, n_gpus)
    processes = []

    t_start = time.time()
    for i, (offset, count) in enumerate(shards):
        gpu_id = gpu_ids[i]
        cmd = build_shard_cmd(args, offset, count, i)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

        log_file = os.path.join(args.output_dir, "logs", f"shard_{i}_gpu{gpu_id}.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        print(f"  [GPU {gpu_id}] Shard {i}: {count} cases (offset={offset}) -> Log: {log_file}")
        
        log_fh = open(log_file, "w")
        proc = subprocess.Popen(
            cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        processes.append((proc, log_fh, gpu_id, i))

    for proc, log_fh, gpu_id, shard_i in processes:
        proc.wait()
        log_fh.close()
        status = "✅ Done" if proc.returncode == 0 else f"❌ Failed (code={proc.returncode})"
        print(f"  [GPU {gpu_id}] Shard {shard_i}: {status}")

    total_time = time.time() - t_start
    print(f"\n  All processes finished in {total_time:.0f}s. Run merge_results.py to aggregate.")

if __name__ == "__main__":
    main()
