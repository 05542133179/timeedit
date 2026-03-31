"""
ROMEExpertEditor — ROME rank-1 ΔW 作为独立 Expert

CKE 适配思路:
- CKE 为每个颜色(冲突组)分配独立 LoRA → 我们为每个时间段分配独立 ROME ΔW
- CKE 同色知识共享参数 → 我们每个时间段的 ΔW 只对该时间段的知识优化
- CKE 不同色知识在不同参数空间 → 我们不同时间段的 ΔW 独立存储，推理时按需应用

关键区别与 ChronoSpace:
- ChronoSpace: 所有 ΔW 永久累加到模型权重 → 互相干扰
- ChronoExpert: ΔW 独立存储，推理时只临时应用匹配的那个 → 零干扰
"""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional
from contextlib import contextmanager

from expert_store import TemporalExpertStore, ExpertSlot
from .hparams import ROMEExpertHparams

# 复用 chronospace 的模型工具
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.model_utils import (
    get_mlp_down_proj,
    get_transformer_layers,
    collect_hidden_at_token,
    find_subject_token_index,
    is_conv1d,
    detect_arch,
    ARCH_MAP,
    _resolve_attr,
)
from utils.prompt_builder import (
    build_edit_prompts,
    build_time_contrastive_targets,
)


@contextmanager
def _freeze_model(model):
    """临时冻结模型所有参数"""
    states = {}
    for name, p in model.named_parameters():
        states[name] = p.requires_grad
        p.requires_grad = False
    try:
        yield
    finally:
        for name, p in model.named_parameters():
            p.requires_grad = states[name]


def _get_mlp_module(model, layer_idx):
    arch = detect_arch(model)
    blocks_attr, mlp_attr = ARCH_MAP[arch][:2]
    blocks = _resolve_attr(model, blocks_attr)
    return _resolve_attr(blocks[layer_idx], mlp_attr)


class ROMEExpertEditor:
    """
    ROME rank-1 Expert 编辑器

    每个时间段对应一个独立的 ΔW，存储在 ExpertStore 中。
    推理时根据输入 prompt 的时间信息路由到正确的 expert 并临时应用。
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        hparams: ROMEExpertHparams,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.hparams = hparams
        self.device = hparams.device
        self.store = TemporalExpertStore()

        # 保存原始权重 (用于还原)
        self._original_weight = get_mlp_down_proj(
            model, hparams.edit_layer
        ).weight.data.clone()

    def edit(self, edit_requests: List[Dict], verbose: bool = True):
        """
        编辑阶段: 为每个时间段创建独立的 ROME ΔW expert

        每条编辑:
        1. 提取 subject token 位置的 MLP 中间激活作为 key
        2. 优化 v* (MLP 期望输出)
        3. 计算 ΔW = (v* - W@k) ⊗ k^T / (k^T@k)
        4. 存入 ExpertStore (不修改模型权重)
        """
        for i, req in enumerate(edit_requests):
            if verbose:
                print(f"  [{i+1}/{len(edit_requests)}] Creating expert for "
                      f"{req['subject']} ({req['since']}-{req['until']}): {req['entity']}")
            self._create_expert(req)

    def _create_expert(self, request: Dict):
        """为单条编辑创建独立的 ROME expert"""
        subject = request["subject"]
        relation = request["relation"]
        entity = request["entity"]
        since = request["since"]
        until = request["until"]
        layer_idx = self.hparams.edit_layer

        prompts = build_edit_prompts(subject, relation, entity, since, until)

        # 使用 time_prompt 如果有
        if "time_prompt" in request and request["time_prompt"]:
            forward_prompt = request["time_prompt"].rstrip("?").rstrip()
            forward_target = " " + entity
        else:
            forward_prompt = prompts["forward_time"][0]
            forward_target = prompts["forward_time"][1]

        # 确保模型权重是原始的 (每个 expert 基于原始权重计算)
        down_proj = get_mlp_down_proj(self.model, layer_idx)
        current_w = down_proj.weight.data.clone()
        down_proj.weight.data.copy_(self._original_weight)

        try:
            # 1. 提取 key 向量
            key_vector, _ = collect_hidden_at_token(
                self.model, self.tokenizer,
                forward_prompt, subject, layer_idx, self.device,
            )

            # 2. 优化 v*
            z_star = self._compute_z(
                forward_prompt, forward_target, subject,
                prompts, layer_idx, since, until,
            )

            # 3. 计算 ΔW
            delta_w = self._compute_delta_w(layer_idx, key_vector, z_star)

            # 4. 存入 Expert Store
            slot = ExpertSlot(
                subject=subject,
                relation=relation,
                entity=entity,
                since=int(since),
                until=int(until),
                delta_w=delta_w.cpu(),
                key_vector=key_vector.cpu(),
            )
            self.store.add_expert(slot)
        finally:
            # 恢复权重
            down_proj.weight.data.copy_(current_w)

    def _compute_z(
        self, forward_prompt, forward_target, subject,
        prompts, layer_idx, since, until,
    ) -> torch.Tensor:
        """优化 MLP 输出的目标值 v* (简化版 compute_z)"""
        device = self.device
        hparams = self.hparams

        input_ids_fwd = self.tokenizer.encode(forward_prompt, return_tensors="pt").to(device)
        hook_pos = find_subject_token_index(self.tokenizer, forward_prompt, subject)
        hidden_size = self.model.config.hidden_size

        delta = torch.zeros(hidden_size, device=device, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=hparams.v_lr, weight_decay=hparams.v_weight_decay)

        # 原始 logits
        with torch.no_grad():
            orig_logits = self.model(input_ids_fwd).logits[0, -1, :].clone()

        # 前向 target
        full_fwd = forward_prompt + forward_target
        full_fwd_ids = self.tokenizer.encode(full_fwd, return_tensors="pt").to(device)
        prompt_fwd_len = len(self.tokenizer.encode(forward_prompt))
        target_entity_ids = full_fwd_ids[0, prompt_fwd_len:]

        mlp_init = [None]

        with _freeze_model(self.model):
            for step in range(hparams.v_num_grad_steps):
                optimizer.zero_grad()
                total_loss = torch.tensor(0.0, device=device, requires_grad=True)
                delta_cast = delta.to(orig_logits.dtype)

                # Entity loss
                handle, init_holder = self._register_mlp_delta_hook(
                    layer_idx, delta_cast, hook_pos
                )
                try:
                    logits_fwd = self.model(full_fwd_ids).logits
                finally:
                    handle.remove()
                if mlp_init[0] is None and init_holder[0] is not None:
                    mlp_init[0] = init_holder[0]

                target_len = target_entity_ids.shape[0]
                pred = logits_fwd[0, prompt_fwd_len - 1: prompt_fwd_len - 1 + target_len, :]
                loss_entity = F.cross_entropy(pred.float(), target_entity_ids, reduction="mean")
                total_loss = total_loss + hparams.lambda_entity * loss_entity

                # KL regularization
                handle2, init_holder2 = self._register_mlp_delta_hook(
                    layer_idx, delta_cast, hook_pos
                )
                try:
                    curr_logits = self.model(input_ids_fwd).logits[0, -1, :]
                finally:
                    handle2.remove()
                if mlp_init[0] is None and init_holder2[0] is not None:
                    mlp_init[0] = init_holder2[0]

                kl_loss = F.kl_div(
                    F.log_softmax(curr_logits.float(), dim=-1),
                    F.softmax(orig_logits.float(), dim=-1),
                    reduction="batchmean",
                )
                total_loss = total_loss + hparams.kl_factor * kl_loss

                total_loss.backward()
                optimizer.step()

                with torch.no_grad():
                    if mlp_init[0] is not None:
                        max_norm = hparams.clamp_norm_factor * mlp_init[0].float().norm()
                    else:
                        max_norm = float('inf')
                    if delta.norm() > max_norm:
                        delta.data = delta.data * (max_norm / delta.norm())

        if mlp_init[0] is not None:
            v_star = mlp_init[0].float() + delta.detach().float()
        else:
            v_star = delta.detach().float()

        return v_star.to(orig_logits.dtype)

    def _register_mlp_delta_hook(self, layer_idx, delta, token_idx):
        """注册 MLP delta hook"""
        mlp_module = _get_mlp_module(self.model, layer_idx)
        target_init_holder = [None]

        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            if target_init_holder[0] is None:
                target_init_holder[0] = hidden[0, token_idx, :].detach().clone()
            hidden = hidden.clone()
            hidden[0, token_idx, :] += delta
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

        handle = mlp_module.register_forward_hook(hook_fn)
        return handle, target_init_holder

    def _compute_delta_w(self, layer_idx, key, z_target) -> torch.Tensor:
        """计算 ROME rank-1 更新 ΔW"""
        down_proj = get_mlp_down_proj(self.model, layer_idx)
        W = down_proj.weight.data

        key = key.to(W.dtype)
        z_target = z_target.to(W.dtype)

        if is_conv1d(down_proj):
            current_output = key @ W
            residual = z_target - current_output
            key_norm_sq = (key @ key) + 1e-8
            delta_w = torch.outer(key, residual) / key_norm_sq
        else:
            current_output = W @ key
            residual = z_target - current_output
            key_norm_sq = (key @ key) + 1e-8
            delta_w = torch.outer(residual, key) / key_norm_sq

        return delta_w

    def generate_with_routing(
        self,
        question: str,
        subject: str,
        question_type: str = None,
        max_new_tokens: int = 20,
    ) -> str:
        """
        推理时:
        1. 路由到匹配的 Expert
        2. 临时应用 ΔW
        3. 生成答案
        4. 还原权重
        """
        layer_idx = self.hparams.edit_layer
        down_proj = get_mlp_down_proj(self.model, layer_idx)

        # 路由
        expert = self.store.route(question, subject, question_type)

        if expert is not None:
            # 临时应用 ΔW
            delta_w = expert.delta_w.to(down_proj.weight.device).to(down_proj.weight.dtype)
            down_proj.weight.data += delta_w

        try:
            # 生成
            model_type = getattr(self.model.config, 'model_type', '').lower()
            if 'llama' in model_type or 'mistral' in model_type:
                wrapped = (f"Answer the following question with a short answer "
                          f"(a few words only).\nQ: {question}\nA:")
            else:
                wrapped = question

            input_ids = self.tokenizer.encode(wrapped, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = output_ids[0, input_ids.shape[1]:]
            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        finally:
            if expert is not None:
                # 还原权重
                down_proj.weight.data -= delta_w

        return answer

    def generate_with_expert(
        self,
        question: str,
        expert: Optional['ExpertSlot'] = None,
        max_new_tokens: int = 20,
    ) -> str:
        """Oracle 模式: 直接指定 expert, 不经过路由"""
        layer_idx = self.hparams.edit_layer
        down_proj = get_mlp_down_proj(self.model, layer_idx)

        if expert is not None and expert.delta_w is not None:
            delta_w = expert.delta_w.to(down_proj.weight.device).to(down_proj.weight.dtype)
            down_proj.weight.data += delta_w

        try:
            model_type = getattr(self.model.config, 'model_type', '').lower()
            if 'llama' in model_type or 'mistral' in model_type:
                wrapped = (f"Answer the following question with a short answer "
                          f"(a few words only).\nQ: {question}\nA:")
            else:
                wrapped = question

            input_ids = self.tokenizer.encode(wrapped, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = output_ids[0, input_ids.shape[1]:]
            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        finally:
            if expert is not None and expert.delta_w is not None:
                down_proj.weight.data -= delta_w

        return answer

    def reset(self):
        """重置 Expert Store"""
        self.store.clear()
        # 恢复模型原始权重
        down_proj = get_mlp_down_proj(self.model, self.hparams.edit_layer)
        down_proj.weight.data.copy_(self._original_weight)
