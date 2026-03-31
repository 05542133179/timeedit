#!/usr/bin/env python3
"""
LoRA Baseline (无 Expert 隔离) — 对照实验

对比:
  - ChronoExpert: 每个时间段一个独立 LoRA → 推理时路由到正确的
  - Baseline:     所有时间段共享一个 LoRA → 顺序训练，推理时始终挂载

用法:
    CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n timeedit \
        python run_lora_baseline.py --max_cases 20 --edit_layer 4 --lora_rank 8
"""
import os
import sys
import json
import time
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
from collections import defaultdict
from contextlib import contextmanager

from transformers import AutoModelForCausalLM, AutoTokenizer
from data.data_loader import load_dataset, get_dataset_stats
from utils.prompt_builder import build_eval_prompts, build_edit_prompts
from utils.model_utils import get_mlp_down_proj
from evaluate import check_answer

MODEL_REGISTRY = {
    "llama2-chat-7b": "/mnt/data/lixudong/models/llama2-chat-7b",
    "llama2-7b":      "/mnt/data/lixudong/models/Llama-2-7b-hf",
}


@contextmanager
def _freeze_model(model):
    states = {}
    for name, p in model.named_parameters():
        states[name] = p.requires_grad
        p.requires_grad = False
    try:
        yield
    finally:
        for name, p in model.named_parameters():
            p.requires_grad = states[name]


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, alpha=16.0):
        super().__init__()
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scaling


def main():
    parser = argparse.ArgumentParser(description="LoRA Baseline (no expert isolation)")
    parser.add_argument("--model", type=str, default="llama2-chat-7b")
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--dataset", type=str, default="dataset/dataset_sampled_1000.json")
    parser.add_argument("--output_dir", type=str, default="chronoexpert_results")
    parser.add_argument("--edit_layer", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl_factor", type=float, default=0.0625)
    args = parser.parse_args()

    model_path = MODEL_REGISTRY.get(args.model, args.model)
    model_name = os.path.basename(model_path)
    exp_name = f"baseline_lora_shared_L{args.edit_layer}_R{args.lora_rank}_{model_name}_n{args.max_cases}"

    print(f"\n{'='*70}")
    print(f"  LoRA Baseline (Shared, No Expert Isolation)")
    print(f"  Experiment: {exp_name}")
    print(f"  Model: {model_path}")
    print(f"  Layer: {args.edit_layer}, Rank: {args.lora_rank}, Epochs: {args.lora_epochs}")
    print(f"{'='*70}")

    # Load model
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.1f}s")

    # Get dimensions
    down_proj = get_mlp_down_proj(model, args.edit_layer)
    in_dim = down_proj.in_features
    out_dim = down_proj.out_features

    # Load data
    edit_groups, eval_groups = load_dataset(args.dataset, max_cases=args.max_cases)
    total_edits = sum(len(g) for g in edit_groups)
    print(f"  Cases: {len(edit_groups)}, Total edits: {total_edits}")

    # Run
    all_case_results = []
    all_details = []
    t_start = time.time()

    for case_idx, (edit_list, eval_records) in enumerate(zip(edit_groups, eval_groups)):
        subject = edit_list[0]["subject"]
        n_edits = len(edit_list)

        # ============================================================
        # 关键区别: 所有编辑共享一个 LoRA (不隔离)
        # ============================================================
        shared_lora = LoRALayer(in_dim, out_dim, rank=args.lora_rank, alpha=16.0).to("cuda")

        # 注册 hook
        down_proj = get_mlp_down_proj(model, args.edit_layer)
        def make_hook(lora_ref):
            def hook_fn(module, input, output):
                x = input[0] if isinstance(input, tuple) else input
                delta = lora_ref(x.float()).to(output.dtype)
                return output + delta
            return hook_fn

        hook_handle = down_proj.register_forward_hook(make_hook(shared_lora))

        # 顺序训练: 对所有编辑使用同一个 LoRA
        t_edit = time.time()
        optimizer = torch.optim.AdamW(shared_lora.parameters(), lr=args.lr, weight_decay=1e-4)

        with _freeze_model(model):
            for req in edit_list:
                entity = req["entity"]
                since = req["since"]
                until = req["until"]

                prompts = build_edit_prompts(req["subject"], req["relation"], entity, since, until)

                # time_prompt → entity
                if req.get("time_prompt"):
                    fwd_prompt = req["time_prompt"].rstrip("?").rstrip()
                    fwd_target = " " + entity
                else:
                    fwd_prompt = prompts["forward_time"][0]
                    fwd_target = prompts["forward_time"][1]

                full_fwd = fwd_prompt + fwd_target
                full_fwd_ids = tokenizer.encode(full_fwd, return_tensors="pt").to("cuda")
                prompt_len = len(tokenizer.encode(fwd_prompt))
                target_ids = full_fwd_ids[0, prompt_len:]

                # simple_time → time
                st_q = req.get("simple_time_q", "")
                st_a = req.get("simple_time_a", [])
                has_st = bool(st_q and st_a)
                if has_st:
                    st_prompt = st_q.rstrip("?").rstrip()
                    st_target = f" {since} to {until}"
                    full_st = st_prompt + st_target
                    full_st_ids = tokenizer.encode(full_st, return_tensors="pt").to("cuda")
                    st_prompt_len = len(tokenizer.encode(st_prompt))
                    st_target_ids = full_st_ids[0, st_prompt_len:]

                # 原始 logits for KL
                input_ids_fwd = tokenizer.encode(fwd_prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    orig_logits = model(input_ids_fwd).logits[0, -1, :].clone()

                for epoch in range(args.lora_epochs):
                    optimizer.zero_grad()

                    # Entity loss
                    logits = model(full_fwd_ids).logits
                    tgt_len = target_ids.shape[0]
                    pred = logits[0, prompt_len - 1: prompt_len - 1 + tgt_len, :]
                    loss_entity = F.cross_entropy(pred.float(), target_ids, reduction="mean")

                    # Time loss
                    loss_time = torch.tensor(0.0, device="cuda")
                    if has_st:
                        st_logits = model(full_st_ids).logits
                        st_tgt_len = st_target_ids.shape[0]
                        st_pred = st_logits[0, st_prompt_len - 1: st_prompt_len - 1 + st_tgt_len, :]
                        loss_time = F.cross_entropy(st_pred.float(), st_target_ids, reduction="mean")

                    # KL
                    curr_logits = model(input_ids_fwd).logits[0, -1, :]
                    kl_loss = F.kl_div(
                        F.log_softmax(curr_logits.float(), dim=-1),
                        F.softmax(orig_logits.float(), dim=-1),
                        reduction="batchmean",
                    )

                    total_loss = loss_entity + loss_time + args.kl_factor * kl_loss
                    total_loss.backward()
                    optimizer.step()

        edit_time = time.time() - t_edit

        # 评估: LoRA 始终挂载, 不区分 expert
        t_eval = time.time()
        shared_lora.eval()
        by_qtype = defaultdict(lambda: {"correct": 0, "total": 0})
        details = []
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
                # current 只测最后一条
                if qtype == "current" and not is_last:
                    continue

                # 生成 (LoRA 始终挂载)
                wrapped = (f"Answer the following question with a short answer "
                          f"(a few words only).\nQ: {question}\nA:")
                input_ids = tokenizer.encode(wrapped, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model.generate(
                        input_ids, max_new_tokens=20, do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                answer = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

                correct = check_answer(answer, expected, qtype)
                by_qtype[qtype]["total"] += 1
                by_qtype[qtype]["correct"] += int(correct)
                details.append({
                    "question_type": qtype, "question": question,
                    "expected": expected, "predicted": answer, "correct": correct,
                })

        eval_time = time.time() - t_eval

        # 移除 hook
        hook_handle.remove()

        all_case_results.append(dict(by_qtype))
        all_details.extend(details)

        # Progress
        qtype_strs = []
        for qt in ["current", "before", "after", "simple_entity", "simple_time"]:
            if qt in by_qtype:
                c, t = by_qtype[qt]["correct"], by_qtype[qt]["total"]
                qtype_strs.append(f"{qt}: {c}/{t}")

        elapsed = time.time() - t_start
        eta = elapsed / (case_idx + 1) * (len(edit_groups) - case_idx - 1)
        print(f"  [{case_idx+1}/{len(edit_groups)}] {subject} ({n_edits} edits, "
              f"edit={edit_time:.1f}s, eval={eval_time:.1f}s, ETA={eta:.0f}s) | "
              f"{', '.join(qtype_strs)}")

    total_time = time.time() - t_start

    # Aggregate
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    for cr in all_case_results:
        for qt, counts in cr.items():
            agg[qt]["correct"] += counts["correct"]
            agg[qt]["total"] += counts["total"]

    print(f"\n{'='*60}")
    print(f"LoRA Baseline (Shared, No Expert) Results")
    print(f"{'='*60}")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)
    total_c, total_t = 0, 0
    results = {}
    for qt in ["current", "before", "after", "simple_entity", "simple_time"]:
        if qt in agg:
            c, t = agg[qt]["correct"], agg[qt]["total"]
            acc = c / t * 100 if t > 0 else 0
            print(f"{qt:<20} {acc:>9.2f}% {c:>10} {t:>10}")
            total_c += c
            total_t += t
            results[qt] = {"accuracy": round(acc, 2), "correct": c, "total": t}
    overall = total_c / total_t * 100 if total_t > 0 else 0
    print("-" * 50)
    print(f"{'OVERALL':<20} {overall:>9.2f}% {total_c:>10} {total_t:>10}")
    print("=" * 60)
    print(f"\nTotal time: {total_time:.1f}s ({total_time/max(len(edit_groups),1):.1f}s/case)")

    # Save
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    summary = {
        "experiment": exp_name,
        "type": "baseline_shared_lora",
        "model": model_path,
        "edit_layer": args.edit_layer,
        "lora_rank": args.lora_rank,
        "lora_epochs": args.lora_epochs,
        "max_cases": args.max_cases,
        "results": results,
        "overall_accuracy": round(overall, 2),
        "total_time": round(total_time, 1),
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(exp_dir, "details.json"), "w") as f:
        json.dump(all_details, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {exp_dir}/")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
