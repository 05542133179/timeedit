"""
数据集加载与预处理

加载时序知识编辑数据集，按 caseid 分组并按时间排序。
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def load_dataset(
    path: str,
    max_cases: int = -1,
) -> Tuple[List[List[Dict]], List[List[Dict]]]:
    """
    加载并预处理时序知识编辑数据集。

    Args:
        path: JSON 文件路径
        max_cases: 最大加载 case 数量（-1 表示不限制）

    Returns:
        (edit_groups, eval_groups):
            edit_groups: 按 caseid 分组、按 since 排序的编辑请求列表
                         每组是一个 List[Dict]，表示同一实体的时间链
            eval_groups: 与 edit_groups 对应的评测数据列表
    """
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 按 caseid 分组
    groups: Dict[int, List[Dict]] = defaultdict(list)
    for record in raw_data:
        cid = record.get("caseid", 0)
        groups[cid].append(record)

    # 排序
    case_ids = sorted(groups.keys())
    if max_cases > 0:
        case_ids = case_ids[:max_cases]

    edit_groups = []
    eval_groups = []

    for cid in case_ids:
        records = groups[cid]
        # 按 since 排序
        records.sort(key=lambda r: int(r.get("since", "0")))

        edit_list = []
        eval_list = []
        for rec in records:
            # 提取 simple_time 问答 (用于 LoRA 多任务训练)
            st = rec.get("questions", {}).get("simple_time", {})
            edit_list.append({
                "caseid": cid,
                "subject": rec["subject"],
                "relation": rec["relation"],
                "entity": rec["entity"],
                "since": rec["since"],
                "until": rec["until"],
                "time_prompt": rec.get("time_prompt", ""),
                "simple_time_q": st.get("q", ""),
                "simple_time_a": st.get("a", []),
            })
            eval_list.append(rec)  # 完整记录（包含 questions）

        edit_groups.append(edit_list)
        eval_groups.append(eval_list)

    return edit_groups, eval_groups


def get_dataset_stats(path: str) -> Dict:
    """获取数据集的基本统计信息"""
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    case_ids = set()
    relations = set()
    question_counts = defaultdict(int)

    for record in raw_data:
        case_ids.add(record.get("caseid", 0))
        relations.add(record.get("relation", ""))
        questions = record.get("questions", {})
        for qtype in ["current", "before", "after", "simple_entity", "simple_time"]:
            qdata = questions.get(qtype, {})
            if qdata.get("q") is not None:
                question_counts[qtype] += 1

    return {
        "total_records": len(raw_data),
        "total_cases": len(case_ids),
        "relations": list(relations),
        "question_counts": dict(question_counts),
    }
