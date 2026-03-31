"""
SelfRouter — Self-Routing via Temporal Probing (SRTP)

核心创新:
- 利用 LLM 自身隐藏状态进行路由, 取代外部 DeBERTa (~180M → ~0 额外参数)
- 每个 Expert 训练时已保存 key_vector (MLP 中间激活)
- 推理时: 提取问题的 MLP 激活 → 与 Expert key_vectors 做余弦相似度 → 路由

方法:
1. 基础版 (Zero-Param): 直接用 cosine similarity
2. 进阶版 (Probe): 训练轻量投影头 (~16K 参数)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from expert_store import ExpertSlot
from utils.model_utils import (
    collect_hidden_at_token,
    find_subject_token_index,
    get_mlp_down_proj,
    detect_arch,
    ARCH_MAP,
    _resolve_attr,
)


class SelfRouter:
    """
    LLM 内部路由器 — 利用模型自身的 MLP 激活进行路由

    工作原理:
    1. 每个 Expert 保存了训练时的 key_vector (subject 在 edit_layer 的 MLP 中间激活)
    2. 推理时, 提取 question 的 last-token 在 edit_layer 的 hidden state
    3. 通过 cosine similarity 找到最匹配的 Expert
    """

    def __init__(self, model, tokenizer, edit_layer: int = 5, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.edit_layer = edit_layer
        self.device = device

    @torch.no_grad()
    def route(self, question: str, experts: List[ExpertSlot]) -> Optional[ExpertSlot]:
        """
        路由: 用 LLM hidden states 选择最匹配的 Expert

        Args:
            question: 评测问题
            experts: 候选 Expert 列表 (同一 subject 的所有时间段)

        Returns:
            最匹配的 ExpertSlot
        """
        if not experts:
            return None
        if len(experts) == 1:
            return experts[0]

        # 过滤掉没有 key_vector 的 Expert
        valid_experts = [e for e in experts if e.key_vector is not None]
        if not valid_experts:
            return experts[-1]  # fallback: 最新 expert

        # ---- 提取 question 的隐藏状态 ----
        q_hidden = self._extract_hidden(question)

        # ---- 与每个 Expert 的 key_vector 计算余弦相似度 ----
        scores = []
        for expert in valid_experts:
            key = expert.key_vector.to(self.device).float()
            sim = F.cosine_similarity(q_hidden.unsqueeze(0), key.unsqueeze(0), dim=1)
            scores.append(sim.item())

        # ---- 返回最高分的 Expert ----
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return valid_experts[best_idx]

    def _extract_hidden(self, text: str) -> torch.Tensor:
        """
        提取 text 在 edit_layer 的最后一个 token 的 hidden state

        Returns:
            shape (hidden_dim,)
        """
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)

        # 前向传播, 收集所有层的 hidden states
        outputs = self.model(input_ids, output_hidden_states=True)
        # hidden_states[i] shape: (1, seq_len, hidden_dim)
        # index = edit_layer + 1 因为 hidden_states[0] 是 embedding output
        hidden = outputs.hidden_states[self.edit_layer + 1]

        # 取最后一个 token 的隐藏状态
        last_hidden = hidden[0, -1, :].float()

        return last_hidden

    @torch.no_grad()
    def route_with_subject(
        self,
        question: str,
        subject: str,
        experts: List[ExpertSlot],
    ) -> Optional[ExpertSlot]:
        """
        增强版路由: 结合 subject token 位置的 MLP 中间激活

        比基础版更精准, 因为 key_vector 本身就是 subject token 的 MLP 激活
        """
        if not experts:
            return None
        if len(experts) == 1:
            return experts[0]

        valid_experts = [e for e in experts if e.key_vector is not None]
        if not valid_experts:
            return experts[-1]

        # 尝试提取 subject token 位置的 MLP 中间激活
        try:
            q_key, _ = collect_hidden_at_token(
                self.model, self.tokenizer,
                question, subject, self.edit_layer, self.device,
            )
        except Exception:
            # 如果提取失败 (subject 未找到), fallback 到基础版
            return self.route(question, experts)

        q_key = q_key.float()

        # 与每个 Expert 的 key_vector 计算余弦相似度
        scores = []
        for expert in valid_experts:
            key = expert.key_vector.to(self.device).float()
            sim = F.cosine_similarity(q_key.unsqueeze(0), key.unsqueeze(0), dim=1)
            scores.append(sim.item())

        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return valid_experts[best_idx]

    def __repr__(self):
        return f"SelfRouter(edit_layer={self.edit_layer}, method='cosine_similarity')"
