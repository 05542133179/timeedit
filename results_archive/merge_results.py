#!/usr/bin/env python3
"""
合并多卡生成的切片数据 (shards)。

用法示例:
  python merge_results.py --target_dir ./llama-2-7b-chat-hf/chronoexpert_lora_L5_R8_llama-2-7b-chat-hf_n20
"""
import os
import json
import argparse
from glob import glob
from collections import defaultdict
from datetime import datetime

def merge_results(target_dir):
    print(f"Merging results in: {target_dir}")
    shard_dirs = glob(os.path.join(target_dir, "shard_*"))
    if not shard_dirs:
        print("No shards found!")
        return

    all_details = []
    all_case_summaries = []
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    total_time = 0
    experiment_name = os.path.basename(target_dir.rstrip("/"))

    for sdir in sorted(shard_dirs):
        summary_f = os.path.join(sdir, "summary.json")
        details_f = os.path.join(sdir, "details.json")
        cases_f = os.path.join(sdir, "case_summaries.json")

        if os.path.exists(summary_f):
            try:
                with open(summary_f) as f:
                    summary = json.load(f)
                for qtype, counts in summary.get("results", {}).items():
                    agg[qtype]["correct"] += counts["correct"]
                    agg[qtype]["total"] += counts["total"]
                total_time += summary.get("total_time_seconds", 0)
            except Exception as e:
                print(f"Error reading {summary_f}: {e}")

        if os.path.exists(details_f):
            try:
                with open(details_f) as f:
                    all_details.extend(json.load(f))
            except:
                pass
        
        if os.path.exists(cases_f):
            try:
                with open(cases_f) as f:
                    all_case_summaries.extend(json.load(f))
            except:
                pass

    results = {}
    for qtype, counts in agg.items():
        total = counts["total"]
        acc = counts["correct"] / total * 100 if total > 0 else 0
        results[qtype] = {
            "accuracy": round(acc, 2),
            "correct": counts["correct"],
            "total": total,
        }

    merged_summary = {
        "experiment": experiment_name,
        "results": results,
        "total_time_seconds": round(total_time, 1),
        "n_shards": len(shard_dirs),
        "timestamp": datetime.now().isoformat(),
    }

    with open(os.path.join(target_dir, "summary.json"), "w") as f:
        json.dump(merged_summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(target_dir, "details.json"), "w") as f:
        json.dump(all_details, f, indent=2, ensure_ascii=False)
    with open(os.path.join(target_dir, "case_summaries.json"), "w") as f:
        json.dump(all_case_summaries, f, indent=2, ensure_ascii=False)

    print("Success! Merged data saved to:")
    print(f"  - {os.path.join(target_dir, 'summary.json')}")
    print(f"  - {os.path.join(target_dir, 'details.json')}")
    print(f"  - {os.path.join(target_dir, 'case_summaries.json')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_dir", type=str, required=True, help="Path to experiment directory containing shard_* folders")
    args = parser.parse_args()
    merge_results(args.target_dir)
