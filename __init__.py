"""
ChronoExpert — CKE-Inspired Conflict-Aware Temporal Knowledge Editing

核心思想 (adapted from CKE):
- 同 subject+relation 不同时间段 = 不同"颜色" (冲突组)
- 每个时间段 (颜色) 维护独立的 expert 参数空间
- 推理时根据 prompt 中的时间信息路由到对应 expert

两种 Expert 变体:
- rome_expert: ROME rank-1 ΔW 作为 expert
- lora_expert: 独立 LoRA adapter 作为 expert
"""

from .expert_store import TemporalExpertStore
