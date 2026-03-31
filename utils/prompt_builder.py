"""
ChronoSpace Prompt 构建工具

将结构化的时序知识编辑数据转换为模型可接受的 Prompt-Target 对。
"""
from typing import Dict, List, Tuple, Optional


# ---- 关系类型到自然语言模板的映射 ----
RELATION_TEMPLATES = {
    "<isMarriedTo>": {
        "forward":          "{subject} is married to",
        "forward_time":     "From {since} to {until}, {subject} is married to",
        "reverse_time":     "{subject} was married to {entity} during the period of",
    },
    "<playsFor>": {
        "forward":          "{subject} plays for",
        "forward_time":     "From {since} to {until}, {subject} plays for",
        "reverse_time":     "{subject} played for {entity} during the period of",
    },
    "<hasCapital>": {
        "forward":          "The capital of {subject} is",
        "forward_time":     "From {since} to {until}, the capital of {subject} is",
        "reverse_time":     "{entity} was the capital of {subject} during the period of",
    },
    "<isLeaderOf>": {
        "forward":          "The leader of {subject} is",
        "forward_time":     "From {since} to {until}, the leader of {subject} is",
        "reverse_time":     "{entity} was the leader of {subject} during the period of",
    },
    "<isAffiliatedTo>": {
        "forward":          "{subject} is affiliated with",
        "forward_time":     "From {since} to {until}, {subject} is affiliated with",
        "reverse_time":     "{subject} was affiliated with {entity} during the period of",
    },
    "<isCitizenOf>": {
        "forward":          "{subject} is a citizen of",
        "forward_time":     "From {since} to {until}, {subject} is a citizen of",
        "reverse_time":     "{subject} was a citizen of {entity} during the period of",
    },
    "<owns>": {
        "forward":          "{subject} owns",
        "forward_time":     "From {since} to {until}, {subject} owns",
        "reverse_time":     "{subject} owned {entity} during the period of",
    },
    "<hasWonPrize>": {
        "forward":          "{subject} has won",
        "forward_time":     "From {since} to {until}, {subject} has won",
        "reverse_time":     "{subject} won {entity} during the period of",
    },
    "<graduatedFrom>": {
        "forward":          "{subject} graduated from",
        "forward_time":     "From {since} to {until}, {subject} graduated from",
        "reverse_time":     "{subject} graduated from {entity} during the period of",
    },
    "<worksAt>": {
        "forward":          "{subject} works at",
        "forward_time":     "From {since} to {until}, {subject} works at",
        "reverse_time":     "{subject} worked at {entity} during the period of",
    },
    "<created>": {
        "forward":          "{subject} created",
        "forward_time":     "From {since} to {until}, {subject} created",
        "reverse_time":     "{subject} created {entity} during the period of",
    },
}

# 默认模板（用于未在上面列出的关系类型）
DEFAULT_TEMPLATES = {
    "forward":      "{subject} is related to",
    "forward_time": "From {since} to {until}, {subject} is related to",
    "reverse_time": "{subject} was related to {entity} during the period of",
}


def _get_templates(relation: str) -> Dict[str, str]:
    """获取指定关系类型对应的 Prompt 模板"""
    return RELATION_TEMPLATES.get(relation, DEFAULT_TEMPLATES)


def build_edit_prompts(
    subject: str,
    relation: str,
    entity: str,
    since: str,
    until: str,
) -> Dict[str, Tuple[str, str]]:
    """
    为一条时序事实构建编辑所需的所有 Prompt-Target 对。

    Returns:
        dict with keys:
            'forward':      (prompt, target_entity)
            'forward_time': (prompt_with_time, target_entity)
            'reverse_time': (prompt_reverse, target_time_str)
    """
    templates = _get_templates(relation)
    fmt = dict(subject=subject, entity=entity, since=since, until=until)

    return {
        "forward": (
            templates["forward"].format(**fmt),
            f" {entity}",
        ),
        "forward_time": (
            templates["forward_time"].format(**fmt),
            f" {entity}",
        ),
        "reverse_time": (
            templates["reverse_time"].format(**fmt),
            f" {since} to {until}",
        ),
    }


def build_eval_prompts(record: dict) -> List[Dict]:
    """
    从一条数据集记录中提取所有可用的评测问题。

    Args:
        record: 数据集中的一条 JSON 记录

    Returns:
        评测项列表，每项包含:
            {
                'question_type': str,
                'question': str,
                'expected_answers': List[str],
                'sub_type': str,                # 'original' / 'paraphrased' / 'locality' / 'reversed'
            }
    """
    results = []
    questions = record.get("questions", {})

    for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
        qdata = questions.get(qtype, {})
        q = qdata.get("q")
        a = qdata.get("a", [])

        if q is None or len(a) == 0:
            continue

        # 原始问题
        results.append({
            "question_type": qtype,
            "question": q,
            "expected_answers": a,
            "sub_type": "original",
        })

        # generated 中的衍生问题
        gen = qdata.get("generated")
        if gen is None:
            continue

        if gen.get("paraphrased_question"):
            results.append({
                "question_type": qtype,
                "question": gen["paraphrased_question"],
                "expected_answers": a,
                "sub_type": "paraphrased",
            })

    return results


def build_time_contrastive_targets(since: str, until: str) -> Tuple[List[str], List[str]]:
    """
    为时间边距对比损失生成正负样本年份。

    Returns:
        positive_years: 区间内的年份字符串列表（正样本）
        negative_years: 区间外的年份字符串列表（负样本）
    """
    try:
        t_start = int(since)
        t_end = int(until)
    except (ValueError, TypeError):
        return [], []

    positive_years = [str(y) for y in range(t_start, t_end + 1)]

    # 负样本：区间前后各取若干年
    neg_range = max(5, (t_end - t_start) // 2)
    negative_years = (
        [str(y) for y in range(t_start - neg_range, t_start)]
        + [str(y) for y in range(t_end + 1, t_end + 1 + neg_range)]
    )

    return positive_years, negative_years
