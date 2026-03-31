"""
DDLLoRAExpertEditor — Disentangled Dual-LoRA Expert

核心创新:
- 将 1 个 LoRA 拆成 2 个功能解耦的 LoRA:
  - Entity-LoRA: 只学 time_prompt → entity
  - Time-LoRA:   只学 simple_time_q → time
- 推理时根据问题类型选择激活哪个 LoRA
- 训练数据完全不变, 只是架构拆分

解决的问题:
- 94% 的 before/after 错误是因为单 LoRA 内
  entity 任务和 time 任务冲突 (Task Interference)
- 拆分后, Entity-LoRA 不会被 time 任务"污染"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional
from contextlib import contextmanager

from expert_store import TemporalExpertStore, ExpertSlot
from .hparams import LoRAExpertHparams
from .editor import LoRALayer, _freeze_model

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils.model_utils import (
    get_mlp_down_proj,
    collect_hidden_at_token,
)
from utils.prompt_builder import build_edit_prompts


class DDLLoRAExpertEditor:
    """
    Disentangled Dual-LoRA Expert Editor

    每个时间段训练两个独立 LoRA:
    - Entity-LoRA: time_prompt → entity (用于 current/before/after/simple_entity)
    - Time-LoRA:   entity_q → time range (用于 simple_time)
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

        self._active_hook = None

    def edit(self, edit_requests: List[Dict], verbose: bool = True):
        """编辑阶段: 为每个时间段训练独立的 Entity-LoRA 和 Time-LoRA"""
        for i, req in enumerate(edit_requests):
            if verbose:
                print(f"  [{i+1}/{len(edit_requests)}] Training DDL expert for "
                      f"{req['subject']} ({req['since']}-{req['until']}): {req['entity']}")
            self._train_expert(req)

    def _train_expert(self, request: Dict):
        """为单条编辑训练两个解耦的 LoRA expert

        Entity-LoRA: time_prompt → entity (e.g. "From 2005 to 2007, X plays for" → "AEK Athens")
        Time-LoRA:   simple_time → time   (e.g. "When did X play for AEK Athens?" → "2005 to 2007")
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

        # ---- 初始化两个 LoRA ----
        entity_lora = LoRALayer(
            self.in_dim, self.out_dim,
            rank=hparams.lora_rank, alpha=hparams.lora_alpha,
        ).to(self.device)

        time_lora = LoRALayer(
            self.in_dim, self.out_dim,
            rank=max(hparams.lora_rank // 2, 4),  # Time-LoRA 用更小的 rank
            alpha=hparams.lora_alpha,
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

        down_proj = get_mlp_down_proj(self.model, hparams.edit_layer)

        # ============================
        # 训练 Entity-LoRA (只用任务1)
        # ============================
        # 原始 logits for KL
        with torch.no_grad():
            orig_logits_ent = self.model(input_ids_fwd).logits[0, -1, :].clone()

        def hook_fn_entity(module, input, output):
            x = input[0] if isinstance(input, tuple) else input
            delta = entity_lora(x.float()).to(output.dtype)
            return output + delta

        hook_handle = down_proj.register_forward_hook(hook_fn_entity)

        optimizer_ent = torch.optim.AdamW(
            entity_lora.parameters(),
            lr=hparams.learning_rate,
            weight_decay=hparams.weight_decay,
        )

        with _freeze_model(self.model):
            for epoch in range(hparams.num_epochs):
                optimizer_ent.zero_grad()

                # 只有 Entity loss
                logits = self.model(full_fwd_ids).logits
                target_len = target_ids.shape[0]
                pred = logits[0, prompt_fwd_len - 1: prompt_fwd_len - 1 + target_len, :]
                loss_entity = F.cross_entropy(pred.float(), target_ids, reduction="mean")

                # KL loss
                curr_logits = self.model(input_ids_fwd).logits[0, -1, :]
                kl_loss = F.kl_div(
                    F.log_softmax(curr_logits.float(), dim=-1),
                    F.softmax(orig_logits_ent.float(), dim=-1),
                    reduction="batchmean",
                )

                total_loss = hparams.lambda_entity * loss_entity + hparams.kl_factor * kl_loss
                total_loss.backward()
                optimizer_ent.step()

        hook_handle.remove()

        # ============================
        # 训练 Time-LoRA (只用任务2)
        # ============================
        time_lora_params = None
        if has_st:
            input_ids_st = self.tokenizer.encode(st_prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                orig_logits_time = self.model(input_ids_st).logits[0, -1, :].clone()

            def hook_fn_time(module, input, output):
                x = input[0] if isinstance(input, tuple) else input
                delta = time_lora(x.float()).to(output.dtype)
                return output + delta

            hook_handle_t = down_proj.register_forward_hook(hook_fn_time)

            optimizer_time = torch.optim.AdamW(
                time_lora.parameters(),
                lr=hparams.learning_rate,
                weight_decay=hparams.weight_decay,
            )

            with _freeze_model(self.model):
                for epoch in range(hparams.num_epochs):
                    optimizer_time.zero_grad()

                    # 只有 Time loss
                    st_logits = self.model(full_st_ids).logits
                    st_tgt_len = st_target_ids.shape[0]
                    st_pred = st_logits[0, st_prompt_len - 1: st_prompt_len - 1 + st_tgt_len, :]
                    loss_time = F.cross_entropy(st_pred.float(), st_target_ids, reduction="mean")

                    # KL loss
                    curr_logits_t = self.model(input_ids_st).logits[0, -1, :]
                    kl_loss_t = F.kl_div(
                        F.log_softmax(curr_logits_t.float(), dim=-1),
                        F.softmax(orig_logits_time.float(), dim=-1),
                        reduction="batchmean",
                    )

                    total_loss_t = hparams.lambda_entity * loss_time + hparams.kl_factor * kl_loss_t
                    total_loss_t.backward()
                    optimizer_time.step()

            hook_handle_t.remove()
            time_lora_params = time_lora.get_params_dict()

        # ---- 保存到 ExpertStore ----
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
            lora_params=entity_lora.get_params_dict(),   # Entity-LoRA
            time_lora_params=time_lora_params,             # Time-LoRA
            key_vector=key_vector.cpu(),
        )
        self.store.add_expert(slot)

    def _activate_lora(self, expert, question_type: str):
        """根据问题类型选择激活 Entity-LoRA 还是 Time-LoRA"""
        if question_type == "simple_time" and expert.time_lora_params is not None:
            params = expert.time_lora_params
            rank = max(self.hparams.lora_rank // 2, 4)
        else:
            params = expert.lora_params  # Entity-LoRA
            rank = self.hparams.lora_rank

        if params is None:
            return None

        lora = LoRALayer(
            self.in_dim, self.out_dim,
            rank=rank, alpha=self.hparams.lora_alpha,
        ).to(self.device)
        lora.load_params_dict(params, device=self.device)
        lora.eval()

        down_proj = get_mlp_down_proj(self.model, self.hparams.edit_layer)

        def hook_fn(module, input, output):
            x = input[0] if isinstance(input, tuple) else input
            with torch.no_grad():
                delta = lora(x.float()).to(output.dtype)
            return output + delta

        hook_handle = down_proj.register_forward_hook(hook_fn)
        return hook_handle

    def _generate(self, question: str, max_new_tokens: int = 20) -> str:
        """生成答案"""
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
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate_with_routing(
        self,
        question: str,
        subject: str,
        question_type: str = None,
        max_new_tokens: int = 20,
    ) -> str:
        """推理: 路由 + Task-Aware LoRA 选择 + 生成"""
        expert = self.store.route(question, subject, question_type)

        hook_handle = None
        if expert is not None:
            hook_handle = self._activate_lora(expert, question_type)

        try:
            answer = self._generate(question, max_new_tokens)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        return answer

    def generate_with_expert(
        self,
        question: str,
        expert=None,
        max_new_tokens: int = 20,
        question_type: str = None,
    ) -> str:
        """Oracle 模式: 直接指定 expert + Task-Aware LoRA 选择"""
        hook_handle = None
        if expert is not None:
            # 根据 question_type 选择 LoRA; 如果未指定, 默认用 Entity-LoRA
            qtype = question_type or "entity"
            hook_handle = self._activate_lora(expert, qtype)

        try:
            answer = self._generate(question, max_new_tokens)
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
