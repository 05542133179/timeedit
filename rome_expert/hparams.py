"""
ROME Expert Hyperparameters
"""
from dataclasses import dataclass
from typing import List


@dataclass
class ROMEExpertHparams:
    """ROME rank-1 Expert 的超参数"""

    # 编辑层
    edit_layer: int = 5
    """ROME 编辑层 (对齐 LLaMA-2-7B 的 layer 5)"""

    # v* 优化参数 (对齐 ROME)
    v_num_grad_steps: int = 50
    v_lr: float = 5e-1
    v_weight_decay: float = 1e-3
    clamp_norm_factor: float = 4.0
    kl_factor: float = 0.0625

    # 损失权重
    lambda_entity: float = 1.0
    lambda_time: float = 0.0      # 默认关闭时间损失 (专注 entity)
    lambda_margin: float = 0.0

    # 设备
    device: str = "cuda"
    fp16: bool = True

    @classmethod
    def from_model_name(cls, model_name: str) -> "ROMEExpertHparams":
        name_lower = model_name.lower()
        if "llama" in name_lower:
            return cls(edit_layer=5)
        elif "gpt-j" in name_lower or "gptj" in name_lower:
            return cls(edit_layer=5)
        else:
            return cls(edit_layer=5)
