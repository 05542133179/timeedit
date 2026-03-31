"""
ChronoSpace 评估模块

评估编辑后的模型在 5 类时序问题上的准确率。
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from utils.prompt_builder import build_eval_prompts


def generate_answer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    question: str,
    max_new_tokens: int = 20,
    device: str = "cuda",
) -> str:
    """用模型生成问题的答案"""
    # 对 chat/instruct 模型添加 QA 格式引导短回答
    model_type = getattr(model.config, 'model_type', '').lower()
    if 'llama' in model_type or 'mistral' in model_type:
        wrapped = f"Answer the following question with a short answer (a few words only).\nQ: {question}\nA:"
    else:
        wrapped = question

    input_ids = tokenizer.encode(wrapped, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy
            pad_token_id=tokenizer.eos_token_id,
        )
    # 只解码新生成的 token
    new_tokens = output_ids[0, input_ids.shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer


def check_answer(
    predicted: str,
    expected_answers: List[str],
    question_type: str,
) -> bool:
    """
    检查模型输出是否匹配期望答案。

    对于 simple_time 类型：只要预测中包含期望答案列表中的任一年份即可。
    对于其他类型：双向包含匹配 (expected⊆predicted 或 predicted⊆expected)。
    """
    # 清理预测：去标点，取第一个句子
    predicted_clean = predicted.strip().rstrip('.!?,;:').strip()
    predicted_lower = predicted_clean.lower()

    if question_type == "simple_time":
        # 年份匹配: 预测中包含任意一个有效年份即正确
        for ans in expected_answers:
            if ans in predicted:
                return True
        return False
    else:
        # 实体匹配: 双向包含
        for ans in expected_answers:
            ans_lower = ans.lower().strip()
            # expected ⊆ predicted (原逻辑)
            if ans_lower in predicted_lower:
                return True
            # predicted ⊆ expected (新增: "Manchester City" ⊆ "Manchester City F.C.")
            if predicted_lower in ans_lower and len(predicted_lower) > 2:
                return True
        return False


def evaluate_case(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    eval_records: List[Dict],
    device: str = "cuda",
    max_new_tokens: int = 20,
) -> Dict:
    """
    评估一个 case（同一实体的完整时间链）的所有问题。

    Returns:
        {
            'by_qtype': {
                'current': {'correct': int, 'total': int},
                'before': {...},
                'after': {...},
                'simple_entity': {...},
                'simple_time': {...},
            },
            'by_subtype': {
                'original': {'correct': int, 'total': int},
                'paraphrased': {...},
                'locality': {...},
                'reversed': {...},
            },
            'details': [...]  # 每个问题的详细结果
        }
    """
    by_qtype = defaultdict(lambda: {"correct": 0, "total": 0})
    by_subtype = defaultdict(lambda: {"correct": 0, "total": 0})
    details = []

    # 先收集原模型对 locality 问题的回答（编辑前应该保存）
    # 这里简化处理：locality 问题跳过，因为需要原模型的回答作为基准
    # 完整实现中应在编辑前收集 locality 的 baseline 答案

    for record in eval_records:
        eval_items = build_eval_prompts(record)

        for item in eval_items:
            qtype = item["question_type"]
            sub_type = item["sub_type"]
            question = item["question"]
            expected = item["expected_answers"]

            # Locality 问题需要与编辑前对比，这里先标记为 skip
            if sub_type == "locality":
                continue

            if len(expected) == 0:
                continue

            predicted = generate_answer(
                model, tokenizer, question,
                max_new_tokens=max_new_tokens, device=device,
            )
            is_correct = check_answer(predicted, expected, qtype)

            by_qtype[qtype]["total"] += 1
            by_qtype[qtype]["correct"] += int(is_correct)

            by_subtype[sub_type]["total"] += 1
            by_subtype[sub_type]["correct"] += int(is_correct)

            details.append({
                "question_type": qtype,
                "sub_type": sub_type,
                "question": question,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
            })

    return {
        "by_qtype": dict(by_qtype),
        "by_subtype": dict(by_subtype),
        "details": details,
    }


def aggregate_results(case_results: List[Dict]) -> Dict:
    """汇总所有 case 的评估结果"""
    agg_qtype = defaultdict(lambda: {"correct": 0, "total": 0})
    agg_subtype = defaultdict(lambda: {"correct": 0, "total": 0})

    for result in case_results:
        for qtype, counts in result["by_qtype"].items():
            agg_qtype[qtype]["correct"] += counts["correct"]
            agg_qtype[qtype]["total"] += counts["total"]
        for stype, counts in result["by_subtype"].items():
            agg_subtype[stype]["correct"] += counts["correct"]
            agg_subtype[stype]["total"] += counts["total"]

    # 计算准确率
    qtype_acc = {}
    for qtype, counts in agg_qtype.items():
        total = counts["total"]
        acc = counts["correct"] / total if total > 0 else 0.0
        qtype_acc[qtype] = {
            "accuracy": round(acc * 100, 2),
            "correct": counts["correct"],
            "total": total,
        }

    subtype_acc = {}
    for stype, counts in agg_subtype.items():
        total = counts["total"]
        acc = counts["correct"] / total if total > 0 else 0.0
        subtype_acc[stype] = {
            "accuracy": round(acc * 100, 2),
            "correct": counts["correct"],
            "total": total,
        }

    return {
        "by_question_type": qtype_acc,
        "by_sub_type": subtype_acc,
    }


def print_results(results: Dict):
    """打印格式化的评估结果"""
    print("\n" + "=" * 60)
    print("ChronoSpace Evaluation Results")
    print("=" * 60)

    print("\n--- By Question Type ---")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)
    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        if qtype in results["by_question_type"]:
            r = results["by_question_type"][qtype]
            print(f"{qtype:<20} {r['accuracy']:>9.2f}% {r['correct']:>10} {r['total']:>10}")

    print("\n--- By Sub Type ---")
    print(f"{'Type':<20} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print("-" * 50)
    for stype in ["original", "paraphrased"]:
        if stype in results["by_sub_type"]:
            r = results["by_sub_type"][stype]
            print(f"{stype:<20} {r['accuracy']:>9.2f}% {r['correct']:>10} {r['total']:>10}")

    print("=" * 60)
