#!/usr/bin/env python3
"""
ChronoExpert + Learned DeBERTa Router 评估脚本

用法:
    # Learned routing (DeBERTa)
    CUDA_VISIBLE_DEVICES=0 conda run -n abp4 --no-capture-output \
        python eval_with_router.py --router_model router_model/best --max_cases 20

    # Oracle routing (上限)
    CUDA_VISIBLE_DEVICES=0 conda run -n abp4 --no-capture-output \
        python eval_with_router.py --oracle --max_cases 20

    # Heuristic routing (baseline)
    CUDA_VISIBLE_DEVICES=0 conda run -n abp4 --no-capture-output \
        python eval_with_router.py --heuristic --max_cases 20
"""
import os
import sys
import json
import time
import argparse
import torch
import torch.nn.functional as F
from collections import defaultdict
from datetime import datetime

from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    AutoModelForMultipleChoice, AutoTokenizer as AutoTokenizerRouter,
)
from data.data_loader import load_dataset, get_dataset_stats
from utils.prompt_builder import build_eval_prompts, build_edit_prompts
from evaluate import check_answer

# ============================================================
# Model Registry
# ============================================================
MODEL_REGISTRY = {
    "llama2-chat-7b": "models/llama-2-7b-chat-hf",
    "llama2-7b":      "models/llama-2-7b",
}


# ============================================================
# DeBERTa Router
# ============================================================
class LearnedRouter:
    """DeBERTa-based multiple-choice router"""

    def __init__(self, model_path, device="cuda", max_length=128):
        self.tokenizer = AutoTokenizerRouter.from_pretrained(model_path)
        self.model = AutoModelForMultipleChoice.from_pretrained(model_path)
        self.model = self.model.to(device).eval()
        self.device = device
        self.max_length = max_length

    @torch.no_grad()
    def route(self, question, candidates):
        """
        Args:
            question: str, 问题文本
            candidates: list of str, 候选文本 ["entity, since to until", ...]
        Returns:
            best_idx: int, 分数最高的候选 index
            scores: list of float, 每个候选的 logit 分数
        """
        if not candidates:
            return 0, []
        if len(candidates) == 1:
            return 0, [1.0]

        n = len(candidates)
        encodings = self.tokenizer(
            [question] * n,
            candidates,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # (1, num_choices, seq_len)
        input_ids = encodings["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = encodings["attention_mask"].unsqueeze(0).to(self.device)
        token_type_ids = encodings.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.unsqueeze(0).to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        logits = outputs.logits[0]  # (num_choices,)
        scores = logits.cpu().tolist()
        best_idx = logits.argmax().item()
        return best_idx, scores


# ============================================================
# Heuristic Router (from expert_store.py)
# ============================================================
class HeuristicRouter:
    """启发式路由 (text_match + keyword + type fallback)"""

    def route(self, question, candidates, question_type=None):
        import re
        if not candidates:
            return 0, []
        if len(candidates) == 1:
            return 0, [1.0]

        # Parse candidates to get (entity, since, until)
        parsed = []
        for c in candidates:
            parts = c.rsplit(", ", 1)
            if len(parts) == 2:
                entity = parts[0]
                time_part = parts[1]
                years = re.findall(r'\d{4}', time_part)
                since = int(years[0]) if len(years) >= 1 else 0
                until = int(years[1]) if len(years) >= 2 else 9999
                parsed.append((entity, since, until))
            else:
                parsed.append((c, 0, 9999))

        # Strategy 1: Year match
        q_years = [int(y) for y in re.findall(r'\b(1[89]\d{2}|20[0-3]\d)\b', question)]
        if q_years:
            for idx, (ent, s, u) in enumerate(parsed):
                for y in q_years:
                    if s <= y <= u:
                        return idx, [1.0 if i == idx else 0.0 for i in range(len(candidates))]

        # Strategy 2: Entity keyword match
        q_lower = question.lower()
        for idx, (ent, s, u) in enumerate(parsed):
            if ent.lower() in q_lower:
                return idx, [1.0 if i == idx else 0.0 for i in range(len(candidates))]

        # Strategy 3: Question type fallback
        n = len(candidates)
        if question_type == "current":
            return n - 1, [0.0] * (n - 1) + [1.0]
        elif question_type == "before":
            idx = max(0, n - 2)
            return idx, [1.0 if i == idx else 0.0 for i in range(n)]
        elif question_type == "after":
            return n - 1, [0.0] * (n - 1) + [1.0]

        return n - 1, [0.0] * (n - 1) + [1.0]


# ============================================================
# Oracle Router
# ============================================================
class OracleRouter:
    """Oracle: 直接用 ground truth 匹配"""

    def route(self, question, candidates, expected_answers, question_type=None):
        if not candidates:
            return 0, []
        for idx, cand in enumerate(candidates):
            cand_lower = cand.lower()
            for ans in expected_answers:
                ans_lower = str(ans).lower().strip()
                if ans_lower in cand_lower:
                    return idx, [1.0 if i == idx else 0.0 for i in range(len(candidates))]
        # Fallback
        return len(candidates) - 1, [0.0] * (len(candidates) - 1) + [1.0]


# ============================================================
# LLM Generation
# ============================================================
def generate_answer(model, tokenizer, question, device="cuda", max_new_tokens=20):
    model_type = getattr(model.config, 'model_type', '').lower()
    if 'llama' in model_type or 'mistral' in model_type:
        wrapped = (f"Answer the following question with a short answer "
                   f"(a few words only).\nQ: {question}\nA:")
    else:
        wrapped = question
    input_ids = tokenizer.encode(wrapped, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            input_ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


# ============================================================
# Main Evaluation
# ============================================================
def run_eval(
    llm_model, llm_tokenizer, router, edit_groups, eval_groups,
    router_mode="learned", device="cuda",
):
    """
    ChronoExpert 评估 (LoRA Expert)

    对每个 case:
    1. 为每条编辑训练独立 LoRA expert
    2. 评估时用 router 选择 expert
    3. 挂对应 LoRA hook → generate → check
    """
    from lora_expert.hparams import LoRAExpertHparams
    from lora_expert.editor import LoRAExpertEditor

    hparams = LoRAExpertHparams.from_model_name("llama")
    hparams.device = device
    hparams.fp16 = True

    all_qstats = defaultdict(lambda: {"correct": 0, "total": 0})
    all_details = []
    t_start = time.time()

    for case_idx, (edit_list, eval_records) in enumerate(zip(edit_groups, eval_groups)):
        subject = edit_list[0]["subject"]
        n_edits = len(edit_list)

        # 创建 editor & 训练 experts
        editor = LoRAExpertEditor(llm_model, llm_tokenizer, hparams)
        t_edit = time.time()
        editor.edit(edit_list, verbose=False)
        edit_time = time.time() - t_edit

        # 构造候选列表
        experts = editor.store.get_experts(subject)
        candidates = [f"{e.entity}, {e.since} to {e.until}" for e in experts]

        # 评估
        t_eval = time.time()
        n_records = len(eval_records)

        for rec_idx, record in enumerate(eval_records):
            eval_items = build_eval_prompts(record)
            is_last = (rec_idx == n_records - 1)

            for item in eval_items:
                qtype = item["question_type"]
                sub_type = item["sub_type"]
                question = item["question"]
                expected = item["expected_answers"]

                if sub_type == "locality":
                    continue
                if not expected:
                    continue
                if qtype == "current" and not is_last:
                    continue

                # Route
                if router_mode == "oracle":
                    best_idx, scores = router.route(
                        question, candidates, expected, qtype)
                elif router_mode == "heuristic":
                    best_idx, scores = router.route(
                        question, candidates, qtype)
                else:  # learned
                    best_idx, scores = router.route(question, candidates)

                # Generate with selected expert
                expert = experts[best_idx] if best_idx < len(experts) else (experts[-1] if experts else None)
                predicted = editor.generate_with_expert(
                    question, expert, max_new_tokens=20,
                )

                is_correct = check_answer(predicted, expected, qtype)
                all_qstats[qtype]["total"] += 1
                all_qstats[qtype]["correct"] += int(is_correct)

                all_details.append({
                    "question_type": qtype,
                    "sub_type": sub_type,
                    "question": question,
                    "expected": expected,
                    "predicted": predicted,
                    "correct": is_correct,
                    "routed_to": candidates[best_idx] if best_idx < len(candidates) else "none",
                    "subject": subject,
                })

        eval_time = time.time() - t_eval
        editor.reset()

        # Print progress
        qtype_strs = []
        for qt in ["current", "before", "after", "simple_entity", "simple_time"]:
            s = all_qstats[qt]
            if s["total"] > 0:
                acc = s["correct"] / s["total"] * 100
                qtype_strs.append(f"{qt}: {acc:.0f}%")

        elapsed = time.time() - t_start
        eta = elapsed / (case_idx + 1) * (len(edit_groups) - case_idx - 1)
        print(f"  [{case_idx+1}/{len(edit_groups)}] {subject} ({n_edits} edits, "
              f"edit={edit_time:.1f}s, eval={eval_time:.1f}s, ETA={eta:.0f}s) | "
              f"{', '.join(qtype_strs)}", flush=True)

    return dict(all_qstats), all_details


def main():
    parser = argparse.ArgumentParser(description="ChronoExpert + DeBERTa Router Eval")
    parser.add_argument("--model", default="llama2-chat-7b")
    parser.add_argument("--dataset", default="dataset/dataset_sampled_1000.json")
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--router_model", default="router_model/best",
                        help="Path to trained DeBERTa router")
    parser.add_argument("--oracle", action="store_true",
                        help="Use oracle routing (upper bound)")
    parser.add_argument("--heuristic", action="store_true",
                        help="Use heuristic routing (baseline)")
    parser.add_argument("--output_dir", default="chronoexpert_results")
    parser.add_argument("--edit_layer", type=int, default=5)
    args = parser.parse_args()

    # Determine routing mode
    if args.oracle:
        router_mode = "oracle"
        router_tag = "oracle"
    elif args.heuristic:
        router_mode = "heuristic"
        router_tag = "heuristic"
    else:
        router_mode = "learned"
        router_tag = "deberta"

    device = "cuda"
    model_path = MODEL_REGISTRY.get(args.model, args.model)

    print("=" * 60)
    print(f"ChronoExpert + {router_tag.upper()} Router Evaluation")
    print("=" * 60)
    print(f"LLM: {model_path}")
    print(f"Router: {router_mode}")
    if router_mode == "learned":
        print(f"Router model: {args.router_model}")

    # Load LLM
    t0 = time.time()
    llm_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto",
    )
    llm_tokenizer = AutoTokenizer.from_pretrained(model_path)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model.eval()
    print(f"LLM loaded in {time.time()-t0:.1f}s")

    # Load Router
    if router_mode == "learned":
        router = LearnedRouter(args.router_model, device=device)
        print(f"DeBERTa router loaded")
    elif router_mode == "oracle":
        router = OracleRouter()
    else:
        router = HeuristicRouter()

    # Load data
    edit_groups, eval_groups = load_dataset(args.dataset, max_cases=args.max_cases)
    print(f"Cases: {len(edit_groups)}, Edits: {sum(len(g) for g in edit_groups)}")

    # Run
    qstats, details = run_eval(
        llm_model, llm_tokenizer, router, edit_groups, eval_groups,
        router_mode=router_mode, device=device,
    )

    # Print results
    print(f"\n{'='*60}")
    print(f"RESULTS — {router_tag.upper()} Routing")
    print(f"{'='*60}")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)
    total_c, total_t = 0, 0
    results = {}
    for qt in ["current", "before", "after", "simple_entity", "simple_time"]:
        s = qstats.get(qt, {"correct": 0, "total": 0})
        acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
        print(f"{qt:<20} {acc:>9.2f}% {s['correct']:>10} {s['total']:>10}")
        total_c += s["correct"]
        total_t += s["total"]
        results[qt] = {"accuracy": round(acc, 2), "correct": s["correct"], "total": s["total"]}
    overall = total_c / total_t * 100 if total_t > 0 else 0
    print("-" * 50)
    print(f"{'OVERALL':<20} {overall:>9.2f}% {total_c:>10} {total_t:>10}")
    print("=" * 60)

    # Save
    exp_name = f"chronoexpert_lora_{router_tag}_n{args.max_cases}"
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    summary = {
        "experiment": exp_name,
        "router": router_tag,
        "model": model_path,
        "max_cases": args.max_cases,
        "results": results,
        "overall": round(overall, 2),
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(exp_dir, "details.json"), "w") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {exp_dir}/")


if __name__ == "__main__":
    main()
