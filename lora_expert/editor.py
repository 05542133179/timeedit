"""
LoRAExpertEditor — 独立 LoRA Adapter 作为 Expert

CKE 适配思路:
- CKE 为每个颜色组初始化一套独立 LoRA 参数 ΔW_l
- 我们为每个时间段训练一个独立的 LoRA adapter
- 每个 LoRA adapter 只用该时间段的知识做梯度更新
- 推理时路由到匹配的 LoRA expert 并挂上 hook

与 ChronoLoRA (FiLM) 的区别:
- ChronoLoRA: 共享一套 LoRA，用 FiLM 条件化来区分时间
- LoRAExpert: 每个时间段有完全独立的 LoRA (对应 CKE 的独立参数子空间)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional
from contextlib import contextmanager

from expert_store import TemporalExpertStore, ExpertSlot
from .hparams import LoRAExpertHparams

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.model_utils import (
    get_mlp_down_proj,
    get_transformer_layers,
    collect_hidden_at_token,
    find_subject_token_index,
    detect_arch,
    ARCH_MAP,
    _resolve_attr,
)
from utils.prompt_builder import build_edit_prompts


@contextmanager
def _freeze_model(model):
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


class LoRALayer(nn.Module):
    """
    简洁的 LoRA 层，注入到 MLP down_proj

    output += scaling * B(A(x))
    """
    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)

        # 初始化: A kaiming, B zeros → 初始 LoRA 输出为 0
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scaling

    def get_params_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "lora_A": self.lora_A.weight.data.clone().cpu(),
            "lora_B": self.lora_B.weight.data.clone().cpu(),
        }

    def load_params_dict(self, d: Dict[str, torch.Tensor], device: str = "cuda"):
        self.lora_A.weight.data.copy_(d["lora_A"].to(device))
        self.lora_B.weight.data.copy_(d["lora_B"].to(device))


class LoRAExpertEditor:
    """
    LoRA Expert 编辑器

    每个时间段训练一个独立的 LoRA adapter。
    推理时路由到正确 expert 并临时挂上 hook。
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        hparams: LoRAExpertHparams,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.hparams = hparams
        self.device = hparams.device
        self.store = TemporalExpertStore()

        # 获取 MLP down_proj 维度
        down_proj = get_mlp_down_proj(model, hparams.edit_layer)
        self.in_dim = down_proj.in_features
        self.out_dim = down_proj.out_features

        # 当前活跃的 hook
        self._active_hook = None
        self._active_lora = None

    def edit(self, edit_requests: List[Dict], verbose: bool = True):
        """
        编辑阶段: 为每个时间段训练独立 LoRA expert

        每条编辑:
        1. 初始化新 LoRA(A, B)
        2. 将 LoRA 的 delta 挂到 down_proj 输出
        3. 只用该时间段的 (prompt, entity) 训练
        4. 保存 LoRA 参数到 ExpertStore
        5. 移除 hook (模型恢复)
        """
        for i, req in enumerate(edit_requests):
            if verbose:
                print(f"  [{i+1}/{len(edit_requests)}] Training LoRA expert for "
                      f"{req['subject']} ({req['since']}-{req['until']}): {req['entity']}")
            self._train_expert(req)

    def _train_expert(self, request: Dict):
        """为单条编辑训练独立 LoRA expert (双任务训练)
        
        任务1: time_prompt → entity (e.g. "From 2005 to 2007, X plays for" → "AEK Athens")
        任务2: simple_time → time   (e.g. "When did X play for AEK Athens?" → "2005")
        """
        subject = request["subject"]
        relation = request["relation"]
        entity = request["entity"]
        since = request["since"]
        until = request["until"]
        hparams = self.hparams

        prompts = build_edit_prompts(subject, relation, entity, since, until)

        # ---- 任务1: time_prompt → entity ----
        if "time_prompt" in request and request["time_prompt"]:
            forward_prompt = request["time_prompt"].rstrip("?").rstrip()
            forward_target = " " + entity
        else:
            forward_prompt = prompts["forward_time"][0]
            forward_target = prompts["forward_time"][1]

        # ---- 任务2: simple_time → time answer ----
        simple_time_q = request.get("simple_time_q", "")
        simple_time_a = request.get("simple_time_a", [])
        has_st = bool(simple_time_q and simple_time_a)
        if has_st:
            st_prompt = simple_time_q.rstrip("?").rstrip()
            st_target = f" {since} to {until}"

        # 初始化 LoRA
        lora = LoRALayer(
            self.in_dim, self.out_dim,
            rank=hparams.lora_rank, alpha=hparams.lora_alpha,
        ).to(self.device)

        # ---- 准备任务1训练数据 ----
        full_fwd = forward_prompt + forward_target
        full_fwd_ids = self.tokenizer.encode(full_fwd, return_tensors="pt").to(self.device)
        prompt_fwd_len = len(self.tokenizer.encode(forward_prompt))
        target_ids = full_fwd_ids[0, prompt_fwd_len:]
        input_ids_fwd = self.tokenizer.encode(forward_prompt, return_tensors="pt").to(self.device)

        # ---- 准备任务2训练数据 ----
        if has_st:
            full_st = st_prompt + st_target
            full_st_ids = self.tokenizer.encode(full_st, return_tensors="pt").to(self.device)
            st_prompt_len = len(self.tokenizer.encode(st_prompt))
            st_target_ids = full_st_ids[0, st_prompt_len:]

        # 原始 logits for KL (在挂 hook 之前收集)
        with torch.no_grad():
            orig_logits = self.model(input_ids_fwd).logits[0, -1, :].clone()

        # 注册 hook 在 down_proj 上
        down_proj = get_mlp_down_proj(self.model, hparams.edit_layer)

        def hook_fn(module, input, output):
            x = input[0] if isinstance(input, tuple) else input
            delta = lora(x.float()).to(output.dtype)
            return output + delta

        hook_handle = down_proj.register_forward_hook(hook_fn)

        # 训练 LoRA (冻结模型，只训练 LoRA)
        optimizer = torch.optim.AdamW(
            lora.parameters(),
            lr=hparams.learning_rate,
            weight_decay=hparams.weight_decay,
        )

        with _freeze_model(self.model):
            for epoch in range(hparams.num_epochs):
                optimizer.zero_grad()

                # 任务1: Entity loss (time_prompt → entity)
                logits = self.model(full_fwd_ids).logits
                target_len = target_ids.shape[0]
                pred = logits[0, prompt_fwd_len - 1: prompt_fwd_len - 1 + target_len, :]
                loss_entity = F.cross_entropy(pred.float(), target_ids, reduction="mean")

                # 任务2: Time loss (simple_time → time range)
                loss_time = torch.tensor(0.0, device=self.device)
                if has_st:
                    st_logits = self.model(full_st_ids).logits
                    st_tgt_len = st_target_ids.shape[0]
                    st_pred = st_logits[0, st_prompt_len - 1: st_prompt_len - 1 + st_tgt_len, :]
                    loss_time = F.cross_entropy(st_pred.float(), st_target_ids, reduction="mean")

                # KL loss
                curr_logits = self.model(input_ids_fwd).logits[0, -1, :]
                kl_loss = F.kl_div(
                    F.log_softmax(curr_logits.float(), dim=-1),
                    F.softmax(orig_logits.float(), dim=-1),
                    reduction="batchmean",
                )

                total_loss = (hparams.lambda_entity * loss_entity
                             + hparams.lambda_entity * loss_time
                             + hparams.kl_factor * kl_loss)
                total_loss.backward()
                optimizer.step()

        # 移除 hook
        hook_handle.remove()

        # 保存到 ExpertStore
        key_vector, _ = collect_hidden_at_token(
            self.model, self.tokenizer,
            forward_prompt, subject, hparams.edit_layer, self.device,
        )

        slot = ExpertSlot(
            subject=subject,
            relation=relation,
            entity=entity,
            since=int(since),
            until=int(until),
            lora_params=lora.get_params_dict(),
            key_vector=key_vector.cpu(),
        )
        self.store.add_expert(slot)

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
        2. 加载对应 LoRA 参数并挂上 hook
        3. 生成答案
        4. 移除 hook
        """
        # 路由
        expert = self.store.route(question, subject, question_type)

        hook_handle = None
        if expert is not None and expert.lora_params is not None:
            # 创建 LoRA 并加载参数
            lora = LoRALayer(
                self.in_dim, self.out_dim,
                rank=self.hparams.lora_rank, alpha=self.hparams.lora_alpha,
            ).to(self.device)
            lora.load_params_dict(expert.lora_params, device=self.device)
            lora.eval()

            # 挂 hook 在 down_proj 上
            down_proj = get_mlp_down_proj(self.model, self.hparams.edit_layer)

            def hook_fn(module, input, output):
                x = input[0] if isinstance(input, tuple) else input
                with torch.no_grad():
                    delta = lora(x.float()).to(output.dtype)
                return output + delta

            hook_handle = down_proj.register_forward_hook(hook_fn)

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
            if hook_handle is not None:
                hook_handle.remove()

        return answer

    def generate_with_expert(
        self,
        question: str,
        expert=None,
        max_new_tokens: int = 20,
    ) -> str:
        """Oracle 模式: 直接指定 expert, 不经过路由"""
        hook_handle = None
        if expert is not None and expert.lora_params is not None:
            lora = LoRALayer(
                self.in_dim, self.out_dim,
                rank=self.hparams.lora_rank, alpha=self.hparams.lora_alpha,
            ).to(self.device)
            lora.load_params_dict(expert.lora_params, device=self.device)
            lora.eval()

            down_proj = get_mlp_down_proj(self.model, self.hparams.edit_layer)

            def hook_fn(module, input, output):
                x = input[0] if isinstance(input, tuple) else input
                with torch.no_grad():
                    delta = lora(x.float()).to(output.dtype)
                return output + delta

            hook_handle = down_proj.register_forward_hook(hook_fn)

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
            if hook_handle is not None:
                hook_handle.remove()

        return answer

    def reset(self):
        """重置所有 expert"""
        self.store.clear()
        if self._active_hook is not None:
            self._active_hook.remove()
            self._active_hook = None
