"""
模型工具函数

提供访问 Transformer 模型内部结构（FFN 层、隐藏状态等）的统一接口，
兼容 GPT-2, GPT-J, LLaMA 等主流架构。
"""
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Tuple, Optional, Dict


# ---- 模型架构名到内部模块路径的映射 ----
# 格式: (transformer_blocks_attr, mlp_attr, mlp_down_proj_attr, mlp_up_proj_attr, ln_attr)
ARCH_MAP = {
    "gpt2": ("transformer.h", "mlp", "c_proj", "c_fc", "ln_2"),
    "gptj": ("transformer.h", "mlp", "fc_out", "fc_in", "ln_1"),
    "llama": ("model.layers", "mlp", "down_proj", "up_proj", "input_layernorm"),
}


def detect_arch(model: nn.Module) -> str:
    """根据模型结构自动检测架构类型"""
    model_type = model.config.model_type.lower()
    if "gpt2" in model_type:
        return "gpt2"
    elif "gptj" in model_type or "gpt_j" in model_type:
        return "gptj"
    elif "llama" in model_type:
        return "llama"
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported: gpt2, gptj, llama"
        )


def _resolve_attr(obj, dotted_name: str):
    """通过点号分隔的属性路径获取子模块"""
    for part in dotted_name.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """获取 Transformer 的层列表"""
    arch = detect_arch(model)
    blocks_attr = ARCH_MAP[arch][0]
    return _resolve_attr(model, blocks_attr)


def get_mlp_module(model: nn.Module, layer_idx: int) -> nn.Module:
    """获取指定层的 MLP 模块"""
    layers = get_transformer_layers(model)
    arch = detect_arch(model)
    mlp_attr = ARCH_MAP[arch][1]
    return getattr(layers[layer_idx], mlp_attr)


def get_mlp_down_proj(model: nn.Module, layer_idx: int) -> nn.Linear:
    """获取 MLP 的 down projection 矩阵（即 value 矩阵，ROME 编辑的目标）"""
    mlp = get_mlp_module(model, layer_idx)
    arch = detect_arch(model)
    down_attr = ARCH_MAP[arch][2]
    return getattr(mlp, down_attr)


def get_mlp_up_proj(model: nn.Module, layer_idx: int) -> nn.Linear:
    """获取 MLP 的 up projection 矩阵（即 key 矩阵）"""
    mlp = get_mlp_module(model, layer_idx)
    arch = detect_arch(model)
    up_attr = ARCH_MAP[arch][3]
    return getattr(mlp, up_attr)


def get_layer_norm(model: nn.Module, layer_idx: int) -> nn.Module:
    """获取指定层的 LayerNorm"""
    layers = get_transformer_layers(model)
    arch = detect_arch(model)
    ln_attr = ARCH_MAP[arch][4]
    return getattr(layers[layer_idx], ln_attr)


def get_embedding(model: nn.Module) -> nn.Embedding:
    """获取模型的 token embedding 层"""
    arch = detect_arch(model)
    if arch == "gpt2":
        return model.transformer.wte
    elif arch == "gptj":
        return model.transformer.wte
    elif arch == "llama":
        return model.model.embed_tokens
    raise ValueError(f"No embedding found for arch: {arch}")


def is_conv1d(module: nn.Module) -> bool:
    """检查模块是否是 GPT-2 的 Conv1D（区别于 nn.Linear）"""
    return type(module).__name__ == "Conv1D"


def find_subject_token_index(
    tokenizer: AutoTokenizer,
    prompt: str,
    subject: str,
    mode: str = "subject_last",
) -> int:
    """
    在 prompt 中定位 subject 的 token 索引。

    Args:
        tokenizer: 分词器
        prompt: 完整的 prompt 文本
        subject: subject 字符串
        mode: 定位策略，'subject_last' 表示取 subject 最后一个 token

    Returns:
        token 在 input_ids 中的索引
    """
    prompt_ids = tokenizer.encode(prompt)

    # 找 subject 在 prompt 中的字符位置
    subj_start = prompt.find(subject)
    if subj_start == -1:
        # 如果找不到就用最后一个 non-pad token
        return len(prompt_ids) - 1

    subj_end = subj_start + len(subject)

    if mode == "subject_last":
        # 对 subject 结束位置之前的文本做分词
        prefix_text = prompt[:subj_end]
        prefix_ids = tokenizer.encode(prefix_text)
        return len(prefix_ids) - 1
    else:
        return len(prompt_ids) - 1


def collect_hidden_at_token(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    prompt: str,
    subject: str,
    layer_idx: int,
    device: str = "cuda",
    token_idx: int = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    收集指定层在指定 token 位置的:
      1. MLP 中间激活 (key vector) — 用于 rank-1 更新 c_proj/down_proj
      2. 该层的输出隐藏状态 (hidden state)

    Args:
        token_idx: 要提取的 token 位置。None = subject 最后一个 token,
                   -1 = prompt 的最后一个 token (编码了全部上下文信息)
    """
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    if token_idx is None:
        token_idx = find_subject_token_index(tokenizer, prompt, subject)
    elif token_idx < 0:
        token_idx = input_ids.shape[1] + token_idx  # -1 => last token

    # 使用 hook 捕获 MLP 中间激活
    mlp_mid = {}

    def _capture_hook(name):
        def hook(module, input, output):
            mlp_mid[name] = output
        return hook

    arch = detect_arch(model)
    handles = []

    if arch == "llama":
        # LLaMA SwiGLU: down_proj( silu(gate_proj(x)) * up_proj(x) )
        # 需要 hook gate_proj 和 up_proj 两个模块
        mlp = get_mlp_module(model, layer_idx)
        handles.append(mlp.gate_proj.register_forward_hook(_capture_hook("gate")))
        handles.append(mlp.up_proj.register_forward_hook(_capture_hook("up")))
    else:
        # GPT-2 / GPT-J: hook up_proj (c_fc / fc_in)
        up_proj = get_mlp_up_proj(model, layer_idx)
        handles.append(up_proj.register_forward_hook(_capture_hook("up")))

    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
        hidden = outputs.hidden_states[layer_idx + 1]  # (1, seq_len, hidden_dim)

    for h in handles:
        h.remove()

    # 计算 down_proj 的输入（MLP 中间激活）
    import torch.nn.functional as F

    if arch == "llama":
        gate_out = mlp_mid["gate"][0, token_idx, :]  # (intermediate_size,)
        up_out = mlp_mid["up"][0, token_idx, :]       # (intermediate_size,)
        # SwiGLU: silu(gate) * up
        mlp_activation = F.silu(gate_out) * up_out
    elif arch in ("gpt2", "gptj"):
        up_out = mlp_mid["up"]
        if isinstance(up_out, tuple):
            up_out = up_out[0]
        mlp_activation = F.gelu(up_out[0, token_idx, :])
    else:
        up_out = mlp_mid["up"]
        if isinstance(up_out, tuple):
            up_out = up_out[0]
        mlp_activation = up_out[0, token_idx, :]

    h = hidden[0, token_idx, :]

    return mlp_activation.detach(), h.detach()


