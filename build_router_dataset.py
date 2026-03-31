#!/usr/bin/env python3
"""
构造 DeBERTa Multiple-Choice 路由器训练数据集

输入: router_train.json (24207 records, 7819 cases)
输出: router_mc_train.json, router_mc_val.json

每条样本:
{
    "question": "Which team did X play for before Denizlispor?",
    "candidates": [
        "Samsunspor, 2007 to 2008",
        "Denizlispor, 2008 to 2012",
        ...
    ],
    "label": 0,           # 正确候选的 index
    "question_type": "before",
    "subject": "Feridun Sungur",
    "caseid": "0"
}
"""
import json
import random
import argparse
from collections import defaultdict
from pathlib import Path


def build_candidate_text(record):
    """构造候选文本: 'entity, since to until'"""
    return f"{record['entity']}, {record['since']} to {record['until']}"


def find_matching_index(chain, expected_answers, question_type):
    """根据 expected answers 在时间链中找到匹配的 record index"""
    if not expected_answers:
        return None

    for idx, rec in enumerate(chain):
        entity_lower = rec["entity"].lower()
        for ans in expected_answers:
            ans_lower = str(ans).lower().strip()
            if not ans_lower:
                continue
            # Entity match (双向包含)
            if ans_lower in entity_lower or entity_lower in ans_lower:
                return idx
            # Year match (for simple_time)
            if question_type == "simple_time":
                if ans_lower in rec["since"] or ans_lower in rec["until"]:
                    return idx
    return None


def process_case(case_records):
    """处理一个 case (同 subject 的时间链), 生成所有 MC 样本"""
    samples = []
    n = len(case_records)
    if n < 2:
        return samples  # 至少需要 2 个候选

    # 按 since 排序
    chain = sorted(case_records, key=lambda r: int(r.get("since", "0")))
    candidates = [build_candidate_text(r) for r in chain]
    subject = chain[0]["subject"]
    caseid = chain[0].get("caseid", "")

    for rec_idx, rec in enumerate(chain):
        questions = rec.get("questions", {})

        for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
            qdata = questions.get(qtype, {})
            if not qdata or not qdata.get("q"):
                continue

            question_text = qdata["q"]
            expected = qdata.get("a", [])
            if not expected:
                continue

            # 确定正确 label
            label = None

            if qtype in ("simple_entity", "simple_time"):
                # 当前 record 自身
                label = rec_idx
            elif qtype == "current":
                # 只对最后一条记录生成 (current = 最新)
                if rec_idx != n - 1:
                    continue
                label = n - 1
            elif qtype in ("before", "after"):
                # 用 expected answer 的 entity 匹配时间链
                label = find_matching_index(chain, expected, qtype)

            if label is None:
                continue
            if label < 0 or label >= n:
                continue

            sample = {
                "question": question_text,
                "candidates": candidates,
                "label": label,
                "question_type": qtype,
                "subject": subject,
                "caseid": str(caseid),
            }
            samples.append(sample)

            # 也加入 paraphrased 版本 (数据增强)
            gen = qdata.get("generated", {})
            if gen:
                para_q = gen.get("paraphrased_question", "")
                if para_q:
                    samples.append({
                        "question": para_q,
                        "candidates": candidates,
                        "label": label,
                        "question_type": qtype,
                        "subject": subject,
                        "caseid": str(caseid),
                    })

    return samples


def main():
    parser = argparse.ArgumentParser(description="构造路由器训练数据集")
    parser.add_argument("--input", default="train/router_train.json")
    parser.add_argument("--output_dir", default="train")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="按 subject 分割的验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 按 caseid 分组
    groups = defaultdict(list)
    for r in raw_data:
        groups[r.get("caseid", r["subject"])].append(r)

    print(f"Total records: {len(raw_data)}, Cases: {len(groups)}")

    # 按 subject 分 train/val
    case_ids = list(groups.keys())
    random.shuffle(case_ids)
    n_val = max(1, int(len(case_ids) * args.val_ratio))
    val_ids = set(case_ids[:n_val])
    train_ids = set(case_ids[n_val:])

    print(f"Train cases: {len(train_ids)}, Val cases: {len(val_ids)}")

    # 生成样本
    train_samples = []
    val_samples = []
    skipped_single = 0

    for cid in case_ids:
        records = groups[cid]
        if len(records) < 2:
            skipped_single += 1
            continue
        samples = process_case(records)
        if cid in val_ids:
            val_samples.extend(samples)
        else:
            train_samples.extend(samples)

    print(f"\nSkipped {skipped_single} single-record cases")
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")

    # 统计
    from collections import Counter
    train_qtypes = Counter(s["question_type"] for s in train_samples)
    print(f"\nTrain by question type:")
    for qt, cnt in sorted(train_qtypes.items()):
        print(f"  {qt}: {cnt}")

    n_cands = Counter(len(s["candidates"]) for s in train_samples)
    print(f"\nCandidate count distribution (train):")
    for nc, cnt in sorted(n_cands.items()):
        print(f"  {nc} candidates: {cnt} samples")

    # 保存
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    train_path = output_dir / "router_mc_train.json"
    val_path = output_dir / "router_mc_val.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_samples, f, ensure_ascii=False)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_samples, f, ensure_ascii=False)

    print(f"\nSaved: {train_path} ({len(train_samples)} samples)")
    print(f"Saved: {val_path} ({len(val_samples)} samples)")


if __name__ == "__main__":
    main()
