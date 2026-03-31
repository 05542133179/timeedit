"""
TemporalExpertStore — 时序 Expert 存储与路由

核心思想 (CKE adapted):
- 同一 subject 在不同时间段的知识视为"冲突知识"
- 每个时间段对应一个独立的 Expert (ΔW 或 LoRA)
- 推理时通过路由机制选择正确的 Expert 临时应用

路由策略:
1. text_match: 从 prompt 中正则提取年份，匹配时间区间
2. keyword_entity: 从 prompt 中匹配 entity 关键词
3. latest: 默认返回最新时间段的 expert (适用于 "current" 类问题)
"""
import re
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class ExpertSlot:
    """一个时间段对应的 Expert 信息"""
    subject: str
    relation: str
    entity: str
    since: int
    until: int
    # ROME expert: 存储 ΔW
    delta_w: Optional[torch.Tensor] = None
    # LoRA expert: 存储 LoRA 参数 (lora_A, lora_B weights)
    lora_params: Optional[Dict[str, torch.Tensor]] = None
    # DDL: Time-LoRA 参数 (分离的时间任务 LoRA)
    time_lora_params: Optional[Dict[str, torch.Tensor]] = None
    # 用于路由的 key 向量 (L5 subject token hidden state)
    key_vector: Optional[torch.Tensor] = None


class TemporalExpertStore:
    """
    时序 Expert 的存储与路由管理器

    结构: subject → List[ExpertSlot] (按时间排序)
    """

    def __init__(self):
        self._store: Dict[str, List[ExpertSlot]] = {}

    def add_expert(self, slot: ExpertSlot):
        """添加一个新的 Expert"""
        key = slot.subject
        if key not in self._store:
            self._store[key] = []
        self._store[key].append(slot)
        # 按 since 排序
        self._store[key].sort(key=lambda s: s.since)

    def get_experts(self, subject: str) -> List[ExpertSlot]:
        """获取某个 subject 的所有 experts"""
        return self._store.get(subject, [])

    def route(
        self,
        prompt: str,
        subject: str,
        question_type: str = None,
    ) -> Optional[ExpertSlot]:
        """
        路由: 根据 prompt 内容选择应该激活的 Expert

        路由优先级:
        1. 从 prompt 中提取年份，匹配时间区间
        2. 从 prompt 中匹配 entity 关键词 (如 "after X", "before X")
        3. 如果都没有匹配到:
           - "current" 类问题 → 最新 expert
           - "before" 类问题 → 倒数第二个 expert
           - "after"  类问题 → 最新 expert
           - 其他 → 尝试全部应用 (composition 模式)

        Returns:
            匹配的 ExpertSlot, 或 None
        """
        experts = self.get_experts(subject)
        if not experts:
            return None
        if len(experts) == 1:
            return experts[0]

        # --- 策略 1: 年份匹配 ---
        years_in_prompt = self._extract_years(prompt)
        if years_in_prompt:
            for expert in experts:
                for year in years_in_prompt:
                    if expert.since <= year <= expert.until:
                        return expert

        # --- 策略 2: Entity 关键词匹配 ---
        prompt_lower = prompt.lower()
        for expert in experts:
            entity_lower = expert.entity.lower()
            # 如果 entity 名字出现在问题中
            if entity_lower in prompt_lower:
                return expert

        # --- 策略 3: 问题类型推断 ---
        if question_type == "current":
            return experts[-1]  # 最新
        elif question_type == "before":
            # "before" 问的是"在 X 之前" → 倒数第二个
            if len(experts) >= 2:
                return experts[-2]
            return experts[0]
        elif question_type == "after":
            return experts[-1]  # "after" 问的是"在 X 之后" → 最新
        elif question_type == "simple_entity":
            # simple_entity 通常包含时间信息，上面年份/entity匹配应该已中
            return experts[-1]  # fallback: 最新
        elif question_type == "simple_time":
            # simple_time 包含 entity 名，上面 entity 匹配应该已中
            return experts[-1]

        # Fallback: 最新 expert
        return experts[-1]

    def route_all_matching(
        self,
        prompt: str,
        subject: str,
    ) -> List[ExpertSlot]:
        """
        返回所有可能匹配的 experts（用于 composition 模式）
        """
        experts = self.get_experts(subject)
        if not experts:
            return []

        # 尝试年份匹配
        years = self._extract_years(prompt)
        if years:
            matched = []
            for e in experts:
                for y in years:
                    if e.since <= y <= e.until:
                        matched.append(e)
                        break
            if matched:
                return matched

        # 尝试 entity 匹配
        prompt_lower = prompt.lower()
        matched = [e for e in experts if e.entity.lower() in prompt_lower]
        if matched:
            return matched

        return experts  # 返回全部

    @staticmethod
    def _extract_years(text: str) -> List[int]:
        """从文本中提取 4 位年份"""
        matches = re.findall(r'\b(1[89]\d{2}|20[0-3]\d)\b', text)
        return [int(m) for m in matches]

    def clear(self):
        self._store.clear()

    @property
    def num_experts(self) -> int:
        return sum(len(v) for v in self._store.values())

    @property
    def num_subjects(self) -> int:
        return len(self._store)

    def __repr__(self):
        return (f"TemporalExpertStore(subjects={self.num_subjects}, "
                f"total_experts={self.num_experts})")
