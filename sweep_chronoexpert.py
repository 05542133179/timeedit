#!/usr/bin/env python3
"""
ChronoExpert LoRA 参数扫描实验

扫描维度:
  1. edit_layer: [4, 5, 6, 7, 8]
  2. lora_rank: [4, 8, 16]
  3. lora_epochs: [50, 100]

全部使用 oracle routing, 20 cases
"""
import subprocess
import json
import os
import sys
from datetime import datetime
from itertools import product

# ============================================================
# 扫描空间
# ============================================================
LAYERS = [4, 5, 6, 7, 8]
RANKS = [4, 8]
EPOCHS_LIST = [50]

MAX_CASES = 20
GPU = "2"
VARIANT = "lora"
CONDA_ENV = "timeedit"
OUTPUT_DIR = "chronoexpert_results"

# ============================================================
# 运行单次实验
# ============================================================
def run_one(layer, rank, epochs):
    """运行一次实验，返回结果 dict"""
    exp_name = f"sweep_L{layer}_R{rank}_E{epochs}"
    print(f"\n{'='*60}")
    print(f"  {exp_name}")
    print(f"  layer={layer}, rank={rank}, epochs={epochs}")
    print(f"{'='*60}")

    cmd = [
        "conda", "run", "--no-capture-output", "-n", CONDA_ENV,
        "python", "run_chronoexpert.py",
        "--variant", VARIANT,
        "--max_cases", str(MAX_CASES),
        "--edit_layer", str(layer),
        "--lora_rank", str(rank),
        "--lora_epochs", str(epochs),
        "--output_dir", OUTPUT_DIR,
        "--oracle",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU

    try:
        result = subprocess.run(
            cmd,
            cwd="/mnt/data/lixudong/code/KE/timeedit",
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min per experiment
        )
        stdout = result.stdout
        stderr = result.stderr

        # Parse results from the output
        results = parse_results(stdout)
        results["exp_name"] = exp_name
        results["layer"] = layer
        results["rank"] = rank
        results["epochs"] = epochs
        results["returncode"] = result.returncode

        if result.returncode != 0:
            results["error"] = stderr[-500:] if stderr else "unknown"
            print(f"  ❌ FAILED (exit code {result.returncode})")
        else:
            print(f"  ✅ Done: overall={results.get('overall_acc', 'N/A')}")

        return results

    except subprocess.TimeoutExpired:
        print(f"  ⏰ TIMEOUT")
        return {"exp_name": exp_name, "layer": layer, "rank": rank, "epochs": epochs, "error": "timeout"}
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        return {"exp_name": exp_name, "layer": layer, "rank": rank, "epochs": epochs, "error": str(e)}


def parse_results(stdout):
    """从 stdout 解析结果表格"""
    results = {}
    lines = stdout.split('\n')

    for line in lines:
        line = line.strip()
        # Parse lines like: "current    14.49%         20        138"
        for qtype in ["current", "before", "after", "simple_entity", "simple_time", "OVERALL"]:
            if line.startswith(qtype):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        acc = float(parts[1].rstrip('%'))
                        correct = int(parts[2])
                        total = int(parts[3])
                        key = qtype.lower()
                        results[f"{key}_acc"] = acc
                        results[f"{key}_correct"] = correct
                        results[f"{key}_total"] = total
                        if qtype == "OVERALL":
                            results["overall_acc"] = acc
                    except (ValueError, IndexError):
                        pass

    return results


# ============================================================
# main
# ============================================================
def main():
    print("=" * 70)
    print("ChronoExpert LoRA Parameter Sweep")
    print(f"Layers: {LAYERS}")
    print(f"Ranks: {RANKS}")
    print(f"Epochs: {EPOCHS_LIST}")
    print(f"Total experiments: {len(LAYERS) * len(RANKS) * len(EPOCHS_LIST)}")
    print(f"GPU: {GPU}, Cases: {MAX_CASES}, Oracle: True")
    print("=" * 70)

    all_results = []
    total_exps = len(LAYERS) * len(RANKS) * len(EPOCHS_LIST)

    for i, (layer, rank, epochs) in enumerate(product(LAYERS, RANKS, EPOCHS_LIST)):
        print(f"\n[{i+1}/{total_exps}] Starting sweep_L{layer}_R{rank}_E{epochs}")
        result = run_one(layer, rank, epochs)
        all_results.append(result)

        # Save intermediate results
        sweep_file = os.path.join(OUTPUT_DIR, "sweep_results.json")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(sweep_file, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ============================================================
    # 结果汇总
    # ============================================================
    print("\n\n" + "=" * 90)
    print("PARAMETER SWEEP RESULTS")
    print("=" * 90)
    header = (f"{'Config':<25} {'Current':>8} {'Before':>8} {'After':>8} "
             f"{'S.Ent':>8} {'S.Time':>8} {'OVERALL':>8}")
    print(header)
    print("-" * 90)

    best_result = None
    best_overall = -1

    for r in all_results:
        if "error" in r and r.get("returncode", 1) != 0:
            print(f"{'L'+str(r['layer'])+'_R'+str(r['rank'])+'_E'+str(r['epochs']):<25} {'FAILED':>8}")
            continue

        config = f"L{r['layer']}_R{r['rank']}_E{r['epochs']}"
        cur = f"{r.get('current_acc', 0):.1f}%"
        bef = f"{r.get('before_acc', 0):.1f}%"
        aft = f"{r.get('after_acc', 0):.1f}%"
        se = f"{r.get('simple_entity_acc', 0):.1f}%"
        st = f"{r.get('simple_time_acc', 0):.1f}%"
        ov = f"{r.get('overall_acc', 0):.1f}%"
        print(f"{config:<25} {cur:>8} {bef:>8} {aft:>8} {se:>8} {st:>8} {ov:>8}")

        overall = r.get('overall_acc', 0)
        if overall > best_overall:
            best_overall = overall
            best_result = r

    print("=" * 90)

    if best_result:
        print(f"\n🏆 BEST CONFIG: L{best_result['layer']}_R{best_result['rank']}"
              f"_E{best_result['epochs']} → {best_overall:.1f}%")
        print(f"   Current: {best_result.get('current_acc', 0):.1f}%")
        print(f"   Before:  {best_result.get('before_acc', 0):.1f}%")
        print(f"   After:   {best_result.get('after_acc', 0):.1f}%")
        print(f"   S.Ent:   {best_result.get('simple_entity_acc', 0):.1f}%")
        print(f"   S.Time:  {best_result.get('simple_time_acc', 0):.1f}%")

    # Save final summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "sweep_config": {
            "layers": LAYERS,
            "ranks": RANKS,
            "epochs": EPOCHS_LIST,
            "max_cases": MAX_CASES,
            "oracle": True,
            "variant": VARIANT,
        },
        "best": best_result,
        "all_results": all_results,
    }
    with open(os.path.join(OUTPUT_DIR, "sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSweep results saved to {OUTPUT_DIR}/sweep_summary.json")


if __name__ == "__main__":
    main()
