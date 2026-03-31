"""
LoRA Expert Hyperparameters
"""
from dataclasses import dataclass


@dataclass
class LoRAExpertHparams:
    """LoRA Expert 超参数"""

    # 编辑层
    edit_layer: int = 5
    """LoRA 注入层 (对齐 LLaMA-2-7B 的 layer 5)"""

    # LoRA 参数
    lora_rank: int = 8
    """LoRA 低秩分解维度"""

    lora_alpha: float = 16.0
    """LoRA scaling: output *= alpha / rank"""

    # 训练参数
    num_epochs: int = 50
    """每个 expert 的训练轮数"""

    learning_rate: float = 1e-3
    """LoRA 参数学习率"""

    weight_decay: float = 1e-4

    # 损失权重 (仅 entity)
    lambda_entity: float = 1.0
    kl_factor: float = 0.0625

    # 设备
    device: str = "cuda"
    fp16: bool = True

    @classmethod
    def from_model_name(cls, model_name: str) -> "LoRAExpertHparams":
        name_lower = model_name.lower()
        if "llama" in name_lower:
            return cls(edit_layer=5)
        elif "gpt-j" in name_lower or "gptj" in name_lower:
            return cls(edit_layer=5)
        else:
            return cls(edit_layer=5)
