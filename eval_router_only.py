#!/usr/bin/env python3
"""
纯路由准确率评估 — 不加载 LLaMA，只测 DeBERTa 路由器

对 dataset_sampled_1000.json 中的每个 case:
  1. 构造时间链 (candidates)
  2. 用 build_eval_prompts 生成评测问题
  3. 用 DeBERTa 路由器选择 expert
  4. 与 ground-truth 对比

用法:
  CUDA_VISIBLE_DEVICES=0 python3 eval_router_only.py \
      --router_model router_model/best \
      --dataset dataset/dataset_sampled_1000.json
"""
import os
import json
import time
import argparse
import torch
from collections import defaultdict, Counter
from tqdm import tqdm

from transformers import AutoModelForMultipleChoice, AutoTokenizer
from data.data_loader import load_dataset
from utils.prompt_builder import build_eval_prompts


class RouterEvaluator:
    """DeBERTa 路由器评估器"""

    def __init__(self, model_path, device="cuda", max_length=128):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForMultipleChoice.from_pretrained(model_path)
        self.model = self.model.to(device).eval()
        self.device = device
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, question, candidates):
        """
        Args:
            question: str — 问题文本
            candidates: List[str] — 候选 expert 描述
        Returns:
            predicted_idx: int
        """
        n = len(candidates)
        enc = self.tokenizer(
            [question] * n,
            candidates,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = enc["attention_mask"].unsqueeze(0).to(self.device)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.unsqueeze(0).to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.logits[0].argmax().item()


def find_ground_truth_label(chain, rec_idx, qtype, expected_answers, n_records):
    """确定某个问题应该路由到哪个 expert (时间链的 index)"""
    if qtype in ("simple_entity", "simple_time"):
        return rec_idx
    elif qtype == "current":
        if rec_idx != n_records - 1:
            return None  # current 只对最后一条记录评测
        return n_records - 1
    elif qtype in ("before", "after"):
        # 用 expected answer 在时间链中匹配
        for idx, rec in enumerate(chain):
            entity_lower = rec["entity"].lower()
            for ans in expected_answers:
                ans_lower = str(ans).lower().strip()
                if not ans_lower:
                    continue
                if ans_lower in entity_lower or entity_lower in ans_lower:
                    return idx
        return None
    return None


def main():
    parser = argparse.ArgumentParser(description="DeBERTa 路由器纯准确率评估")
    parser.add_argument("--router_model", type=str, default="router_model/best")
    parser.add_argument("--dataset", type=str, default="dataset/dataset_sampled_1000.json")
    parser.add_argument("--max_cases", type=int, default=-1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    print("=" * 60)
    print("DeBERTa Router — 纯路由准确率评估")
    print("=" * 60)

    # 加载路由器
    print(f"\nLoading router from {args.router_model}...")
    router = RouterEvaluator(args.router_model, device=args.device)
    print("  Router loaded.")

    # 加载数据集
    print(f"\nLoading dataset from {args.dataset}...")
    with open(args.dataset, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 按 caseid 分组
    groups = defaultdict(list)
    for r in raw_data:
        cid = r.get("caseid", 0)
        groups[cid].append(r)

    case_ids = sorted(groups.keys())
    if args.max_cases > 0:
        case_ids = case_ids[:args.max_cases]

    print(f"  Total cases: {len(case_ids)}")

    # 统计
    by_qtype = defaultdict(lambda: {"correct": 0, "total": 0})
    details = []
    errors = []

    t_start = time.time()

    for cid in tqdm(case_ids, desc="Evaluating", unit="case"):
        records = groups[cid]
        if len(records) < 2:
            continue

        # 按 since 排序
        chain = sorted(records, key=lambda r: int(r.get("since", "0")))
        n_records = len(chain)
        subject = chain[0]["subject"]

        # 构造候选文本 (与训练时一致)
        candidates = [f"{r['entity']}, {r['since']} to {r['until']}" for r in chain]

        # 遍历每条记录的问题
        for rec_idx, rec in enumerate(chain):
            eval_items = build_eval_prompts(rec)
            rec_entity = rec.get("entity", "")
            rec_since = rec.get("since", "")
            rec_until = rec.get("until", "")

            for item in eval_items:
                qtype = item["question_type"]
                sub_type = item["sub_type"]
                question = item["question"]
                expected = item["expected_answers"]

                if sub_type == "locality":
                    continue
                if not expected:
                    continue

                # 确定 ground truth label
                gt_label = find_ground_truth_label(
                    chain, rec_idx, qtype, expected, n_records
                )
                if gt_label is None:
                    continue

                # DeBERTa 预测
                pred_label = router.predict(question, candidates)
                is_correct = (pred_label == gt_label)

                by_qtype[qtype]["total"] += 1
                by_qtype[qtype]["correct"] += int(is_correct)

                details.append({
                    "subject": subject,
                    "caseid": str(cid),
                    "question_type": qtype,
                    "question": question,
                    "candidates": candidates,
                    "gt_label": gt_label,
                    "gt_expert": candidates[gt_label],
                    "pred_label": pred_label,
                    "pred_expert": candidates[pred_label],
                    "correct": is_correct,
                })

    elapsed = time.time() - t_start

    # 打印结果
    print(f"\n{'=' * 60}")
    print(f"DeBERTa Router Accuracy (routing only)")
    print(f"{'=' * 60}")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)

    total_c, total_t = 0, 0
    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        if qtype in by_qtype:
            c = by_qtype[qtype]["correct"]
            t = by_qtype[qtype]["total"]
            acc = c / t * 100 if t > 0 else 0
            print(f"{qtype:<20} {acc:>9.2f}% {c:>10} {t:>10}")
            total_c += c
            total_t += t

    overall = total_c / total_t * 100 if total_t > 0 else 0
    print("-" * 50)
    print(f"{'OVERALL':<20} {overall:>9.2f}% {total_c:>10} {total_t:>10}")
    print("=" * 60)
    print(f"\nTime: {elapsed:.1f}s  ({elapsed / max(len(case_ids), 1):.2f}s/case)")

    # 保存详细结果
    output_dir = "ourmethod/router_eval"
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        "model": args.router_model,
        "dataset": args.dataset,
        "total_cases": len(case_ids),
        "results": {},
        "overall_accuracy": round(overall, 2),
        "time_seconds": round(elapsed, 1),
    }
    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        if qtype in by_qtype:
            c = by_qtype[qtype]["correct"]
            t = by_qtype[qtype]["total"]
            summary["results"][qtype] = {
                "accuracy": round(c / t * 100 if t > 0 else 0, 2),
                "correct": c,
                "total": t,
            }

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "details.json"), "w") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_dir}/")
    print(f"  summary.json  — 各类型准确率")
    print(f"  details.json  — 每道题详情 ({len(details)} items)")


if __name__ == "__main__":
    main()
