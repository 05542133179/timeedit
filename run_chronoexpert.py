#!/usr/bin/env python3
"""
ChronoExpert 实验脚本 — CKE-Inspired Conflict-Aware Temporal Knowledge Editing

用法:
    # ROME Expert 变体
    CUDA_VISIBLE_DEVICES=5 python run_chronoexpert.py --variant rome --max_cases 10

    # LoRA Expert 变体
    CUDA_VISIBLE_DEVICES=5 python run_chronoexpert.py --variant lora --max_cases 10

    # 两种都跑
    CUDA_VISIBLE_DEVICES=5 python run_chronoexpert.py --variant both --max_cases 10
"""
import os
import sys
import json
import time
import argparse
import torch
from datetime import datetime
from collections import defaultdict

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.data_loader import load_dataset, get_dataset_stats
from utils.prompt_builder import build_eval_prompts
from evaluate import check_answer


# ============================================================
# DeBERTa Learned Router
# ============================================================
class LearnedRouter:
    """DeBERTa-v3-base multiple-choice 路由器"""

    def __init__(self, model_path, device="cuda", max_length=128):
        from transformers import AutoModelForMultipleChoice, AutoTokenizer as AutoTokR
        self.tokenizer = AutoTokR.from_pretrained(model_path, use_fast=False)
        self.model = AutoModelForMultipleChoice.from_pretrained(model_path)
        self.model = self.model.to(device).eval()
        self.device = device
        self.max_length = max_length
        print(f"  Learned router loaded from {model_path}")

    @torch.no_grad()
    def route(self, question, experts):
        """
        Args:
            question: str
            experts: List[ExpertSlot]
        Returns:
            best ExpertSlot
        """
        if not experts:
            return None
        if len(experts) == 1:
            return experts[0]

        candidates = [f"{e.entity}, {e.since} to {e.until}" for e in experts]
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
        best_idx = outputs.logits[0].argmax().item()
        return experts[best_idx]

# ============================================================
# 模型注册表
# ============================================================
MODEL_REGISTRY = {
    "llama2-chat-7b": "/mnt/data/lixudong/code/KE/timeedit/models/llama2-chat-7b",
    "llama2-7b":      "/mnt/data/lixudong/code/KE/timeedit/models/Llama-2-7b-hf",
    "gpt-j":          "/mnt/data/lixudong/code/KE/timeedit/chronoexpert_project/models/GPT-J",
}


def resolve_model_path(model_name: str) -> str:
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]
    if os.path.exists(model_name):
        return model_name
    raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")


def run_experiment(
    variant: str,
    model_path: str,
    dataset_path: str,
    max_cases: int,
    output_dir: str,
    fp16: bool = True,
    edit_layer: int = 5,
    lora_rank: int = 8,
    lora_epochs: int = 50,
    rome_steps: int = 50,
    oracle: bool = False,
    learned_router=None,
    self_router: bool = False,
    case_offset: int = 0,
    shard_id: int = -1,
    lr: float = 1e-3,
    kl_factor: float = 0.0625,
    lora_alpha: float = 16.0,
):
    """
    运行单次 ChronoExpert 实验

    Args:
        variant: 'rome' 或 'lora'
    """
    model_name = os.path.basename(model_path)
    if oracle:
        router_tag = "_oracle"
    elif self_router:
        router_tag = "_srtp"
    elif learned_router is not None:
        router_tag = "_deberta"
    else:
        router_tag = ""
    if variant in ("lora", "ddl"):
        config_tag = f"_L{edit_layer}_R{lora_rank}_lr{lr}_kl{kl_factor}_a{lora_alpha}"
    else:
        config_tag = f"_L{edit_layer}"
    exp_name = f"chronoexpert_{variant}{router_tag}{config_tag}_{model_name}_n{max_cases}"

    print(f"\n{'='*70}")
    print(f"  ChronoExpert Experiment: {exp_name}")
    print(f"  Variant: {variant.upper()}")
    print(f"  Model: {model_path}")
    print(f"  Edit Layer: {edit_layer}")
    print(f"{'='*70}")

    # ---- 加载模型 ----
    t0 = time.time()
    dtype = torch.float16 if fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.1f}s")

    # ---- 创建编辑器 ----
    if variant == "rome":
        from rome_expert.hparams import ROMEExpertHparams
        from rome_expert.editor import ROMEExpertEditor
        hparams = ROMEExpertHparams.from_model_name(model_path)
        hparams.edit_layer = edit_layer
        hparams.device = "cuda"
        hparams.fp16 = fp16
        hparams.v_num_grad_steps = rome_steps
        EditorClass = ROMEExpertEditor
    elif variant in ("lora", "ddl"):
        from lora_expert.hparams import LoRAExpertHparams
        hparams = LoRAExpertHparams.from_model_name(model_path)
        hparams.edit_layer = edit_layer
        hparams.device = "cuda"
        hparams.fp16 = fp16
        hparams.lora_rank = lora_rank
        hparams.num_epochs = lora_epochs
        hparams.learning_rate = lr
        hparams.kl_factor = kl_factor
        hparams.lora_alpha = lora_alpha
        if variant == "ddl":
            from lora_expert.ddl_editor import DDLLoRAExpertEditor
            EditorClass = DDLLoRAExpertEditor
            print("  Using DDL (Disentangled Dual-LoRA) Editor")
        else:
            from lora_expert.editor import LoRAExpertEditor
            EditorClass = LoRAExpertEditor
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # ---- 加载数据 ----
    edit_groups, eval_groups = load_dataset(dataset_path, max_cases=-1)
    # 支持分片: 从 case_offset 开始取 max_cases 个
    if case_offset > 0:
        edit_groups = edit_groups[case_offset:]
        eval_groups = eval_groups[case_offset:]
    if max_cases > 0:
        edit_groups = edit_groups[:max_cases]
        eval_groups = eval_groups[:max_cases]
    total_edits = sum(len(g) for g in edit_groups)
    print(f"  Cases: {len(edit_groups)} (offset={case_offset}), Total edits: {total_edits}")

    # ---- 运行编辑 + 评估 ----
    all_case_results = []
    all_details = []
    case_summaries = []
    t_start = time.time()

    pbar = tqdm(enumerate(zip(edit_groups, eval_groups)), total=len(edit_groups),
                desc="Cases", dynamic_ncols=True, unit="case")

    for case_idx, (edit_list, eval_records) in pbar:
        subject = edit_list[0]["subject"]
        n_edits = len(edit_list)

        # 创建新 editor (每个 case 独立)
        editor = EditorClass(model, tokenizer, hparams)

        # 编辑阶段
        t_edit = time.time()
        editor.edit(edit_list, verbose=False)
        edit_time = time.time() - t_edit

        # 创建 SelfRouter (在每个 case 中, editor.store 已填充)
        sr = None
        if self_router and not oracle:
            from self_router import SelfRouter
            sr = SelfRouter(model, tokenizer, edit_layer=edit_layer, device="cuda")

        # 评估阶段
        t_eval = time.time()
        case_result = evaluate_case_with_routing(
            editor, eval_records,
            max_new_tokens=20,
            oracle=oracle,
            learned_router=learned_router,
            self_router_obj=sr,
            is_ddl=(variant == "ddl"),
        )
        eval_time = time.time() - t_eval

        # 重置 editor (确保不影响下一个 case)
        editor.reset()

        all_case_results.append(case_result)
        all_details.extend(case_result["details"])

        # 打印进度
        case_summary = {
            "case_idx": case_idx,
            "subject": subject,
            "n_edits": n_edits,
            "edit_time": round(edit_time, 2),
            "eval_time": round(eval_time, 2),
            "n_experts": editor.store.num_experts if hasattr(editor, 'store') else 0,
            "by_qtype": {},
        }

        qtype_strs = []
        for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
            if qtype in case_result["by_qtype"]:
                c = case_result["by_qtype"][qtype]["correct"]
                t = case_result["by_qtype"][qtype]["total"]
                case_summary["by_qtype"][qtype] = {"correct": c, "total": t}
                qtype_strs.append(f"{qtype}: {c}/{t}")

        case_summaries.append(case_summary)

        elapsed = time.time() - t_start
        eta = elapsed / (case_idx + 1) * (len(edit_groups) - case_idx - 1)

        # Update tqdm bar
        total_c = sum(sum(v["correct"] for v in r["by_qtype"].values()) for r in all_case_results)
        total_t = sum(sum(v["total"] for v in r["by_qtype"].values()) for r in all_case_results)
        acc = total_c / total_t * 100 if total_t > 0 else 0
        pbar.set_postfix(acc=f"{acc:.1f}%", eta=f"{eta:.0f}s", edits=n_edits)
        pbar.write(f"  [{case_idx+1}/{len(edit_groups)}] {subject} ({n_edits} edits, "
                   f"edit={edit_time:.1f}s, eval={eval_time:.1f}s) | "
                   f"{', '.join(qtype_strs)}")

    total_time = time.time() - t_start

    # ---- 汇总结果 ----
    agg = aggregate_results(all_case_results)
    print_results(agg, variant)
    print(f"\nTotal time: {total_time:.1f}s ({total_time/max(len(edit_groups),1):.1f}s/case)")

    # ---- 保存结果 ----
    exp_dir = os.path.join(output_dir, model_name, exp_name)
    if shard_id >= 0:
        exp_dir = os.path.join(exp_dir, f"shard_{shard_id}")
    os.makedirs(exp_dir, exist_ok=True)

    summary = {
        "experiment": exp_name,
        "variant": variant,
        "model": model_path,
        "max_cases": max_cases,
        "actual_cases": len(edit_groups),
        "total_edits": total_edits,
        "edit_layer": edit_layer,
        "hparams": {k: str(v) for k, v in vars(hparams).items()},
        "results": agg,
        "total_time_seconds": round(total_time, 1),
        "timestamp": datetime.now().isoformat(),
    }

    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(exp_dir, "details.json"), "w") as f:
        json.dump(all_details, f, indent=2, ensure_ascii=False)
    with open(os.path.join(exp_dir, "case_summaries.json"), "w") as f:
        json.dump(case_summaries, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {exp_dir}/")

    # 释放
    del model
    torch.cuda.empty_cache()

    return summary


def evaluate_case_with_routing(editor, eval_records, max_new_tokens=20, oracle=False,
                               learned_router=None, self_router_obj=None, is_ddl=False):
    """
    评估一个 case 的所有问题

    oracle=True 时: 使用 ground-truth 路由
    learned_router != None 时: 使用 DeBERTa learned 路由
    否则: 使用启发式路由

    改进: current 类型只测评时间链最后一条记录
    """
    by_qtype = defaultdict(lambda: {"correct": 0, "total": 0})
    by_subtype = defaultdict(lambda: {"correct": 0, "total": 0})
    by_qtype_subtype = defaultdict(lambda: {"correct": 0, "total": 0})
    details = []

    n_records = len(eval_records)

    for rec_idx, record in enumerate(eval_records):
        subject = record["subject"]
        rec_entity = record.get("entity", "")
        rec_since = int(record.get("since", 0))
        rec_until = int(record.get("until", 0))
        eval_items = build_eval_prompts(record)
        is_last_record = (rec_idx == n_records - 1)

        for item in eval_items:
            qtype = item["question_type"]
            sub_type = item["sub_type"]
            question = item["question"]
            expected = item["expected_answers"]

            if sub_type == "locality":
                continue
            if len(expected) == 0:
                continue

            # current 类型: 只测评最后一条记录
            if qtype == "current" and not is_last_record:
                continue

            chosen_expert = None

            if oracle:
                # Oracle 路由: 根据 expected answer 找到正确的 expert
                oracle_expert = _find_oracle_expert(
                    editor.store, subject, qtype, expected,
                    rec_entity, rec_since, rec_until
                )
                if is_ddl:
                    predicted = editor.generate_with_expert(
                        question, oracle_expert,
                        max_new_tokens=max_new_tokens,
                        question_type=qtype,
                    )
                else:
                    predicted = editor.generate_with_expert(
                        question, oracle_expert,
                        max_new_tokens=max_new_tokens,
                    )
            elif self_router_obj is not None:
                # SRTP 自路由: 用 LLM hidden states 选择 expert
                experts = editor.store.get_experts(subject)
                chosen_expert = self_router_obj.route_with_subject(
                    question, subject, experts
                )
                if is_ddl:
                    predicted = editor.generate_with_expert(
                        question, chosen_expert,
                        max_new_tokens=max_new_tokens,
                        question_type=qtype,
                    )
                else:
                    predicted = editor.generate_with_expert(
                        question, chosen_expert,
                        max_new_tokens=max_new_tokens,
                    )
            elif learned_router is not None:
                # Learned 路由: DeBERTa 选择 expert
                experts = editor.store.get_experts(subject)
                chosen_expert = learned_router.route(question, experts)
                if is_ddl:
                    predicted = editor.generate_with_expert(
                        question, chosen_expert,
                        max_new_tokens=max_new_tokens,
                        question_type=qtype,
                    )
                else:
                    predicted = editor.generate_with_expert(
                        question, chosen_expert,
                        max_new_tokens=max_new_tokens,
                    )
            else:
                predicted = editor.generate_with_routing(
                    question, subject,
                    question_type=qtype,
                    max_new_tokens=max_new_tokens,
                )

            is_correct = check_answer(predicted, expected, qtype)

            by_qtype[qtype]["total"] += 1
            by_qtype[qtype]["correct"] += int(is_correct)
            by_subtype[sub_type]["total"] += 1
            by_subtype[sub_type]["correct"] += int(is_correct)
            # 按 qtype + subtype 组合统计
            qs_key = f"{qtype}_{sub_type}"
            by_qtype_subtype[qs_key]["total"] += 1
            by_qtype_subtype[qs_key]["correct"] += int(is_correct)

            routed_entity = None
            if oracle and oracle_expert:
                routed_entity = oracle_expert.entity
            elif (self_router_obj is not None or learned_router is not None) and chosen_expert:
                routed_entity = chosen_expert.entity

            details.append({
                "question_type": qtype,
                "sub_type": sub_type,
                "question": question,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "subject": subject,
                "routed_expert_entity": routed_entity,
            })

    return {
        "by_qtype": dict(by_qtype),
        "by_subtype": dict(by_subtype),
        "by_qtype_subtype": dict(by_qtype_subtype),
        "details": details,
    }


def _find_oracle_expert(store, subject, qtype, expected_answers, rec_entity, rec_since, rec_until):
    """
    Oracle 路由: 根据 ground truth 找到正确的 expert

    策略:
    - simple_entity / simple_time / current: 
        答案对应的 entity 就是这条 record 的 entity → 匹配 (entity, since, until)
    - before: 答案是前一个时间段的 entity → 在 experts 中找 entity 匹配的
    - after: 答案是后一个时间段的 entity → 在 experts 中找 entity 匹配的
    """
    experts = store.get_experts(subject)
    if not experts:
        return None

    if qtype in ("simple_entity", "simple_time", "current"):
        # 答案 = 这条 record 的 entity → 直接匹配
        for expert in experts:
            if expert.entity == rec_entity and expert.since == rec_since and expert.until == rec_until:
                return expert

    # before / after: 答案可能是另一个时间段的 entity
    # 直接用 expected answer 在 experts 中匹配 entity
    for expert in experts:
        for ans in expected_answers:
            if ans.lower() in expert.entity.lower() or expert.entity.lower() in ans.lower():
                return expert

    # Fallback: 返回最后一个
    return experts[-1] if experts else None


def aggregate_results(case_results):
    """汇总所有 case 结果 (按 qtype 和 qtype_subtype 两种维度)"""
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    agg_qs = defaultdict(lambda: {"correct": 0, "total": 0})
    for result in case_results:
        for qtype, counts in result["by_qtype"].items():
            agg[qtype]["correct"] += counts["correct"]
            agg[qtype]["total"] += counts["total"]
        for qs_key, counts in result.get("by_qtype_subtype", {}).items():
            agg_qs[qs_key]["correct"] += counts["correct"]
            agg_qs[qs_key]["total"] += counts["total"]

    out = {}
    for qtype, counts in agg.items():
        total = counts["total"]
        acc = counts["correct"] / total * 100 if total > 0 else 0
        out[qtype] = {
            "accuracy": round(acc, 2),
            "correct": counts["correct"],
            "total": total,
        }
    # 按 qtype_subtype 组合
    for qs_key, counts in agg_qs.items():
        total = counts["total"]
        acc = counts["correct"] / total * 100 if total > 0 else 0
        out[qs_key] = {
            "accuracy": round(acc, 2),
            "correct": counts["correct"],
            "total": total,
        }
    return out


def print_results(results, variant):
    """打印格式化结果 (分 original / paraphrased 报告)"""
    print(f"\n{'='*70}")
    print(f"ChronoExpert ({variant.upper()}) Results")
    print(f"{'='*70}")

    # --- 按 qtype 汇总 (5 行) ---
    print(f"\n--- By Question Type (mixed) ---")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)
    total_c, total_t = 0, 0
    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        if qtype in results:
            r = results[qtype]
            print(f"{qtype:<20} {r['accuracy']:>9.2f}% {r['correct']:>10} {r['total']:>10}")
            total_c += r["correct"]
            total_t += r["total"]
    overall = total_c / total_t * 100 if total_t > 0 else 0
    print("-" * 50)
    print(f"{'OVERALL':<20} {overall:>9.2f}% {total_c:>10} {total_t:>10}")

    # --- 按 qtype × subtype 分开报告 (10 行) ---
    print(f"\n--- By Question Type × SubType (original / paraphrased) ---")
    print(f"{'Type':<35} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 65)
    total_c2, total_t2 = 0, 0
    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        for sub in ["original", "paraphrased"]:
            key = f"{qtype}_{sub}"
            if key in results:
                r = results[key]
                label = f"{qtype} ({sub[:4]})"
                print(f"{label:<35} {r['accuracy']:>9.2f}% {r['correct']:>10} {r['total']:>10}")
                total_c2 += r["correct"]
                total_t2 += r["total"]
    overall2 = total_c2 / total_t2 * 100 if total_t2 > 0 else 0
    print("-" * 65)
    print(f"{'OVERALL':<35} {overall2:>9.2f}% {total_c2:>10} {total_t2:>10}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="ChronoExpert — CKE-Inspired Temporal KE")
    parser.add_argument("--variant", type=str, default="both",
                        choices=["rome", "lora", "ddl", "both"],
                        help="Expert variant: rome, lora, or both")
    parser.add_argument("--model", type=str, default="llama2-chat-7b")
    parser.add_argument("--max_cases", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="dataset/dataset_sampled_1000.json")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--edit_layer", type=int, default=5)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="LoRA learning rate")
    parser.add_argument("--kl_factor", type=float, default=0.0625,
                        help="KL regularization factor")
    parser.add_argument("--lora_alpha", type=float, default=16.0,
                        help="LoRA scaling alpha")
    parser.add_argument("--rome_steps", type=int, default=50)
    parser.add_argument("--oracle", action="store_true", default=False,
                        help="Oracle routing: use ground-truth expert assignment")
    parser.add_argument("--learned_router", type=str, default=None,
                        help="Path to trained DeBERTa router (e.g. router_model/best)")
    parser.add_argument("--self_router", action="store_true", default=False,
                        help="Use SRTP self-routing via LLM hidden states")
    parser.add_argument("--case_offset", type=int, default=0,
                        help="Skip first N cases (for multi-GPU sharding)")
    parser.add_argument("--shard_id", type=int, default=-1,
                        help="Shard ID for multi-gpu")
    args = parser.parse_args()

    print("=" * 70)
    print("ChronoExpert — CKE-Inspired Conflict-Aware Temporal KE")
    print("=" * 70)
    stats = get_dataset_stats(args.dataset)
    print(f"Dataset: {stats['total_cases']} cases, {stats['total_records']} records")

    variants = ["rome", "lora"] if args.variant == "both" else [args.variant]
    model_path = resolve_model_path(args.model)

    # Load DeBERTa router if specified
    learned_router = None
    if args.learned_router:
        learned_router = LearnedRouter(args.learned_router, device="cuda")

    all_summaries = []

    for variant in variants:
        try:
            summary = run_experiment(
                variant=variant,
                model_path=model_path,
                dataset_path=args.dataset,
                max_cases=args.max_cases,
                output_dir=args.output_dir,
                fp16=args.fp16,
                edit_layer=args.edit_layer,
                lora_rank=args.lora_rank,
                lora_epochs=args.lora_epochs,
                rome_steps=args.rome_steps,
                oracle=args.oracle,
                learned_router=learned_router,
                self_router=args.self_router,
                case_offset=args.case_offset,
                shard_id=args.shard_id,
                lr=args.lr,
                kl_factor=args.kl_factor,
                lora_alpha=args.lora_alpha,
            )
            all_summaries.append(summary)
        except Exception as e:
            print(f"\n❌ FAILED: {variant}: {e}")
            import traceback
            traceback.print_exc()

    # ---- 对比表 ----
    if len(all_summaries) > 1:
        print(f"\n\n{'='*90}")
        print("VARIANT COMPARISON")
        print(f"{'='*90}")
        header = (f"{'Variant':<30} {'Current':>8} {'Before':>8} {'After':>8} "
                 f"{'S.Ent':>8} {'S.Time':>8} {'Overall':>8}")
        print(header)
        print("-" * 90)
        for s in all_summaries:
            name = s["variant"].upper()
            r = s["results"]
            total_c, total_t = 0, 0
            row = [name]
            for qt in ["current", "before", "after", "simple_entity", "simple_time"]:
                if qt in r:
                    row.append(f"{r[qt]['accuracy']:.1f}%")
                    total_c += r[qt]["correct"]
                    total_t += r[qt]["total"]
                else:
                    row.append("N/A")
            overall = total_c / total_t * 100 if total_t > 0 else 0
            row.append(f"{overall:.1f}%")
            print(f"{row[0]:<30} {row[1]:>8} {row[2]:>8} {row[3]:>8} "
                  f"{row[4]:>8} {row[5]:>8} {row[6]:>8}")
        print("=" * 90)

    # 保存
    if all_summaries:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "comparison.json"), "w") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)
        print(f"\nAll results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
