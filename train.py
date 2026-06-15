import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler
from torch.amp import autocast

from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from tqdm import tqdm

from openprompt.prompts import ManualTemplate, SoftVerbalizer
from openprompt.plms import load_plm

from utils import (
    DEVICE, PTDataset, train_collate_fn, test_collate_fn,
    read_yaml, set_seed, load_examples_map, load_explanations_map
)


def extract_at_mask(outputs: torch.Tensor, loss_ids: torch.Tensor) -> torch.Tensor:
    outputs = outputs[torch.where(loss_ids > 0)]
    outputs = outputs.view(loss_ids.shape[0], -1, outputs.shape[1])
    if outputs.shape[1] == 1:
        outputs = outputs.view(outputs.shape[0], outputs.shape[2])
    return outputs


from transformers import AutoModelForMaskedLM, AutoTokenizer, AutoConfig
from openprompt.plms.lm import LMTokenizerWrapper


def load_deberta_plm(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model_config = AutoConfig.from_pretrained(model_path)
    model = AutoModelForMaskedLM.from_pretrained(model_path)
    return model.to(DEVICE), tokenizer, model_config, LMTokenizerWrapper


def load_teacher_models(config) -> Tuple[Dict, Dict, Dict, Dict]:
    teachers, tokenizers, model_configs, wrap_classes = {}, {}, {}, {}
    teacher_model_type = config.get('teacher_model_type', 'roberta').lower()

    def _load_teacher(name_key, path):
        if not path:
            return
        if teacher_model_type.startswith("deberta"):
            t, tok, mc, wc = load_deberta_plm(path)
        else:
            from openprompt.plms import load_plm as _load
            t, tok, mc, wc = _load(teacher_model_type, path)
        teachers[name_key] = t.to(DEVICE)
        tokenizers[name_key] = tok
        model_configs[name_key] = mc
        wrap_classes[name_key] = wc
        t.eval()
        print(f"Loaded Teacher ({teacher_model_type}) from {path}")

    _load_teacher('original_exp', config.get('teacher1_model_path'))
    _load_teacher('original_example_exp', config.get('teacher2_model_path'))
    _load_teacher('original_example', config.get('teacher3_model_path'))
    return teachers, tokenizers, model_configs, wrap_classes


def evaluate(model, validate_dataloader: DataLoader, verbalizer):
    model.eval()
    n_correct, n_total = 0, 0
    n_implicit_correct, n_implicit_total = 0, 0
    n_explicit_correct, n_explicit_total = 0, 0
    targets_all, outputs_all = None, None

    with torch.no_grad():
        for batch in tqdm(validate_dataloader):
            input_ids, attention_mask, loss_ids, labels, implicit_labels = batch.values()
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            mlm_model_output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            outputs = verbalizer.gather_outputs(mlm_model_output)
            outputs_at_mask = extract_at_mask(outputs=outputs, loss_ids=loss_ids).to(DEVICE)
            mapped_logits = verbalizer.process_outputs(outputs_at_mask, batch=batch).to(DEVICE)

            n_correct += (torch.argmax(mapped_logits, -1) == labels).sum().item()
            n_total += mapped_logits.shape[0]

            if targets_all is None:
                targets_all = labels
                outputs_all = mapped_logits
            else:
                targets_all = torch.cat((targets_all, labels), dim=0)
                outputs_all = torch.cat((outputs_all, mapped_logits), dim=0)

            for i in range(len(implicit_labels)):
                cur_label = int(labels[i])
                cur_pred = int(torch.argmax(mapped_logits[i]))
                if implicit_labels[i] == 1:
                    n_implicit_total += 1
                    if cur_pred == cur_label:
                        n_implicit_correct += 1
                else:
                    n_explicit_total += 1
                    if cur_pred == cur_label:
                        n_explicit_correct += 1

        acc = n_correct / max(n_total, 1)
        f1 = f1_score(
            y_true=targets_all.cpu(),
            y_pred=torch.argmax(outputs_all, -1).cpu(),
            labels=[0, 1, 2],
            average='macro'
        )
        implicit_acc = n_implicit_correct / n_implicit_total if n_implicit_total > 0 else 0.0
        explicit_acc = n_explicit_correct / n_explicit_total if n_explicit_total > 0 else 0.0
        return acc, f1, implicit_acc, explicit_acc


class RLPolicy(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def mutual_information_denoise(
        t_logits: torch.Tensor,
        t_hidden_states: torch.Tensor,
        labels: torch.Tensor,
        loss_ids: torch.Tensor,
        input_ids: torch.Tensor,
        temp: float,
        mi_threshold: float = 0.5,
        aspect_token_ids: list = None,
        text_b_token_ids: list = None,
        tokenizer=None
):
    with torch.no_grad():
        B, C = t_logits.shape
        _, L, H = t_hidden_states.shape
        device = t_logits.device

        gamma = mi_threshold
        tau = temp

        def masked_softmax(logits, mask, dim=1, eps=1e-8):
            mask_bool = mask.bool()
            masked_logits = logits.masked_fill(~mask_bool, -1e4)

            probs = F.softmax(masked_logits, dim=dim)
            probs = probs * mask

            probs = probs / probs.sum(dim=dim, keepdim=True).clamp_min(eps)
            return probs

        auxiliary_mask = torch.zeros(B, L, device=device, dtype=torch.float)

        def find_last_subseq(seq, pattern, end):
            if pattern is None or len(pattern) == 0:
                return -1

            pat_len = len(pattern)

            for i in range(end - pat_len, -1, -1):
                if seq[i:i + pat_len] == pattern:
                    return i

            return -1

        if tokenizer is not None:
            sep_ids = []

            if getattr(tokenizer, "eos_token_id", None) is not None:
                sep_ids.append(tokenizer.eos_token_id)

            if getattr(tokenizer, "sep_token_id", None) is not None:
                sep_ids.append(tokenizer.sep_token_id)

            try:
                eos_encoded = tokenizer.encode("</s>", add_special_tokens=False)
                if len(eos_encoded) > 0:
                    sep_ids.append(eos_encoded[0])
            except Exception:
                pass

            sep_ids = list(set(sep_ids))

            marker_token_list = []

            for marker in [" Example Sentence:", " Explanation:"]:
                try:
                    marker_tokens = tokenizer.encode(marker, add_special_tokens=False)
                    if len(marker_tokens) > 0:
                        marker_token_list.append(marker_tokens)
                except Exception:
                    pass

            for b_idx in range(B):
                seq = input_ids[b_idx].detach().cpu().tolist()

                mask_pos_b = (loss_ids[b_idx] > 0).nonzero(as_tuple=True)[0]
                if len(mask_pos_b) == 0:
                    continue

                mask_pos = mask_pos_b[0].item()

                aux_end = mask_pos

                for i in range(mask_pos - 1, -1, -1):
                    if seq[i] in sep_ids:
                        aux_end = i
                        break

                aux_start = -1
                marker_len = 0

                for marker_tokens in marker_token_list:
                    pos = find_last_subseq(seq, marker_tokens, aux_end)

                    if pos > aux_start:
                        aux_start = pos
                        marker_len = len(marker_tokens)

                if aux_start >= 0:
                    aux_start = aux_start + marker_len

                    if aux_start < aux_end:
                        auxiliary_mask[b_idx, aux_start:aux_end] = 1.0

        probs_raw = F.softmax(t_logits / temp, dim=-1)

        aspect_mask = torch.zeros(B, L, device=device, dtype=torch.float)

        if text_b_token_ids is not None and len(text_b_token_ids) > 0:
            mask_positions = (loss_ids > 0).nonzero(as_tuple=True)

            for b_idx in range(B):
                if b_idx >= len(text_b_token_ids):
                    continue

                text_b_tokens = text_b_token_ids[b_idx]

                if text_b_tokens is None:
                    continue

                if isinstance(text_b_tokens, torch.Tensor):
                    text_b_tokens = text_b_tokens.detach().cpu().tolist()
                elif hasattr(text_b_tokens, "tolist"):
                    text_b_tokens = text_b_tokens.tolist()
                elif isinstance(text_b_tokens, (list, tuple)):
                    text_b_tokens = list(text_b_tokens)
                else:
                    text_b_tokens = [text_b_tokens]

                if len(text_b_tokens) == 0:
                    continue

                seq = input_ids[b_idx].detach().cpu().numpy()
                text_b_array = np.array(text_b_tokens)

                mask_pos_b = mask_positions[1][mask_positions[0] == b_idx]
                mask_pos = mask_pos_b[0].item() if len(mask_pos_b) > 0 else None

                matched = False

                if mask_pos is not None:
                    search_start = max(0, mask_pos - 20)
                    search_end = mask_pos

                    for i in range(search_end - len(text_b_tokens), search_start - 1, -1):
                        if i >= 0 and i + len(text_b_tokens) <= len(seq):
                            if np.array_equal(seq[i:i + len(text_b_tokens)], text_b_array):
                                aspect_mask[b_idx, i:i + len(text_b_tokens)] = 1.0
                                matched = True
                                break

                if not matched:
                    for i in range(len(seq) - len(text_b_tokens) + 1):
                        if np.array_equal(seq[i:i + len(text_b_tokens)], text_b_array):
                            aspect_mask[b_idx, i:i + len(text_b_tokens)] = 1.0
                            break

        if aspect_mask.sum() == 0 and aspect_token_ids is not None and len(aspect_token_ids) > 0:
            for aid in aspect_token_ids:
                aspect_mask = aspect_mask + (input_ids == aid).float()

        aspect_mask = torch.clamp(aspect_mask, 0, 1)

        sentiment_mask = (loss_ids > 0).float()

        hidden_mean = t_hidden_states.mean(dim=1)

        sentiment_count = sentiment_mask.sum(dim=1, keepdim=True)

        sentiment_feat_from_mask = (
                                           t_hidden_states * sentiment_mask.unsqueeze(-1)
                                   ).sum(dim=1) / sentiment_count.clamp_min(1e-8)

        sentiment_feat = torch.where(
            sentiment_count > 0,
            sentiment_feat_from_mask,
            hidden_mean
        )

        aspect_count = aspect_mask.sum(dim=1, keepdim=True)

        aspect_feat_from_mask = (
                                        t_hidden_states * aspect_mask.unsqueeze(-1)
                                ).sum(dim=1) / aspect_count.clamp_min(1e-8)

        aspect_feat = torch.where(
            aspect_count > 0,
            aspect_feat_from_mask,
            sentiment_feat
        )

        h_norm = F.normalize(t_hidden_states, p=2, dim=-1)
        sentiment_feat_norm = F.normalize(sentiment_feat, p=2, dim=-1)
        aspect_feat_norm = F.normalize(aspect_feat, p=2, dim=-1)

        sentiment_sim = (h_norm * sentiment_feat_norm.unsqueeze(1)).sum(dim=-1)
        aspect_sim = (h_norm * aspect_feat_norm.unsqueeze(1)).sum(dim=-1)

        I_mask = masked_softmax(sentiment_sim, auxiliary_mask, dim=1)
        I_a = masked_softmax(aspect_sim, auxiliary_mask, dim=1)

        mi_matrix = (I_mask + I_a) * auxiliary_mask

        aux_count = auxiliary_mask.sum(dim=1, keepdim=True)
        has_aux = aux_count > 0

        I_s = mi_matrix.sum(dim=1, keepdim=True) / aux_count.clamp_min(1e-8)
        I_s = torch.where(has_aux, I_s, torch.zeros_like(I_s))

        mi_confidence = torch.sigmoid((I_s - gamma) * tau)

        mi_confidence = torch.where(
            has_aux,
            mi_confidence,
            torch.zeros_like(mi_confidence)
        )

        uniform_probs = torch.ones_like(probs_raw) / C

        probs_denoised = (
                mi_confidence * probs_raw +
                (1.0 - mi_confidence) * uniform_probs
        )

        probs_denoised = probs_denoised / probs_denoised.sum(
            dim=-1,
            keepdim=True
        ).clamp_min(1e-8)

        return probs_denoised, mi_matrix


def key_to_short(k: str) -> str:
    if k == 'original_example':       return 'teacher1'
    if k == 'original_exp':           return 'teacher2'
    if k == 'original_example_exp':   return 'teacher3'
    return k


def train(
        model,
        teachers: Dict[str, nn.Module],
        teacher_verbalizers: Dict[str, SoftVerbalizer],
        train_dataloader: DataLoader,
        validate_dataloader: DataLoader,
        optimizer: AdamW,
        schedular,
        verbalizer: SoftVerbalizer,
        config: dict,
        optimizer_for_verbalizer: AdamW = None,
):
    DEVICE_ = DEVICE
    global_steps = 0
    max_val_acc, max_val_f1, max_val_epoch = 0, 0, 0

    use_ema = bool(config.get('use_ema', False))
    ema_decay = float(config.get('ema_decay', 0.999))
    ema_shadow = None
    if use_ema:
        ema_shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    grad_accum_steps = int(config.get('grad_accum_steps', 1))
    use_amp = bool(config.get('use_amp', True)) and torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)

    teacher_keys = list(teachers.keys())
    use_rl_policy = bool(config.get('use_rl_policy', True))
    use_dual_policy = bool(config.get('use_dual_policy', True))
    state_dim = int(config.get('agent_state_dim', 4))
    hidden = int(config.get('agent_hidden_dim', 32))
    num_teachers = len(teacher_keys)
    policy_input_dim = state_dim * num_teachers

    rl_policy_imp = None
    rl_policy_exp = None
    rl_policy_shared = None
    rl_optimizer_imp = None
    rl_optimizer_exp = None
    rl_optimizer_shared = None

    if use_rl_policy:
        if use_dual_policy:
            rl_policy_imp = RLPolicy(in_dim=policy_input_dim, out_dim=num_teachers, hidden_dim=hidden).to(DEVICE_)
            rl_policy_exp = RLPolicy(in_dim=policy_input_dim, out_dim=num_teachers, hidden_dim=hidden).to(DEVICE_)
            rl_lr = float(config.get('agent_lr', 1e-4))
            rl_optimizer_imp = AdamW(rl_policy_imp.parameters(), lr=rl_lr)
            rl_optimizer_exp = AdamW(rl_policy_exp.parameters(), lr=rl_lr)
        else:
            rl_policy_shared = RLPolicy(in_dim=policy_input_dim, out_dim=num_teachers, hidden_dim=hidden).to(DEVICE_)
            rl_lr = float(config.get('agent_lr', 1e-4))
            rl_optimizer_shared = AdamW(rl_policy_shared.parameters(), lr=rl_lr)

    rl_temperature = float(config.get('rl_temperature', 1.0))
    entropy_w = float(config.get('agent_entropy_weight', 0.01))

    kd_weight = float(config.get('kd_weight', 0.8))
    kd_temp = float(config.get('kd_temperature', 2.0))
    reward_kd_weight = float(config.get('reward_kd_weight', kd_weight))
    explicit_ce_weight = float(config.get('explicit_ce_weight', 1.0))
    balance_ie_by_loss = bool(config.get('balance_ie_by_loss', False))

    for i_epoch in range(config['epoch_num']):
        print("-" * 100)
        mi_status = "MI Denoise ON" if config.get('use_mi_denoise', True) else "MI Denoise OFF"
        if use_rl_policy:
            policy_type = "Dual Policy" if use_dual_policy else "Single Policy"
            rl_status = f"RL Policy ON ({policy_type})"
        else:
            rl_status = "RL Policy OFF (Avg Fusion)"
        print(f"Epoch: {i_epoch} | {mi_status} | {rl_status}")

        model.train()
        for t in teachers.values():
            t.eval()

        total_correct, total_seen = 0, 0
        loss_cum = 0.0

        for batch in tqdm(train_dataloader):
            global_steps += 1
            if (global_steps - 1) % grad_accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
                if optimizer_for_verbalizer is not None:
                    optimizer_for_verbalizer.zero_grad(set_to_none=True)
                if use_rl_policy:
                    if use_dual_policy:
                        if rl_optimizer_imp is not None:
                            rl_optimizer_imp.zero_grad(set_to_none=True)
                        if rl_optimizer_exp is not None:
                            rl_optimizer_exp.zero_grad(set_to_none=True)
                    else:
                        if rl_optimizer_shared is not None:
                            rl_optimizer_shared.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(DEVICE_)
            attention_mask = batch["attention_mask"].to(DEVICE_)
            labels = batch["labels"].to(DEVICE_)
            loss_ids = batch["loss_ids"].to(DEVICE_)
            implicit_labels = batch["implicit_labels"].to(DEVICE_)

            with autocast(device_type='cuda', enabled=use_amp):
                mlm_out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )

            teacher_probs_list: List[torch.Tensor] = []
            teacher_feats_vecs: List[torch.Tensor] = []
            with torch.no_grad(), autocast(device_type='cuda', enabled=use_amp):
                for key in teacher_keys:
                    prefix = key_to_short(key)
                    t_input_ids = batch.get(f"{prefix}_input_ids")
                    t_attn_mask = batch.get(f"{prefix}_attention_mask")
                    t_loss_ids = batch.get(f"{prefix}_loss_ids")
                    if t_input_ids is None or t_attn_mask is None or t_loss_ids is None:
                        continue

                    t_input_ids = t_input_ids.to(DEVICE_)
                    t_attn_mask = t_attn_mask.to(DEVICE_)
                    t_loss_ids = t_loss_ids.to(DEVICE_)

                    tout = teachers[key](
                        input_ids=t_input_ids,
                        attention_mask=t_attn_mask,
                        output_hidden_states=True
                    )

                    t_feat_vec = extract_at_mask(tout.hidden_states[-1], t_loss_ids).detach()
                    teacher_feats_vecs.append(t_feat_vec)

                    t_outputs = teacher_verbalizers[key].gather_outputs(tout)
                    t_outputs_at_mask = extract_at_mask(t_outputs, t_loss_ids).to(DEVICE_)
                    t_logits = teacher_verbalizers[key].process_outputs(t_outputs_at_mask, batch=batch).to(DEVICE_)

                    if config.get('use_mi_denoise', True):
                        mi_threshold = float(config.get('mi_denoise_threshold', 0.5))
                        aspect_token_ids = config.get('aspect_token_ids', None)
                        text_b_token_ids = None
                        if key in teacher_verbalizers:
                            teacher_tokenizer = teacher_verbalizers[key].tokenizer
                            text_b_strs = batch.get('text_b_strs', None)
                            if text_b_strs is not None:
                                text_b_token_ids = []
                                for text_b_str in text_b_strs:
                                    text_b_tokenized = teacher_tokenizer(text_b_str, add_special_tokens=False,
                                                                         return_tensors=None)
                                    text_b_token_ids.append(
                                        text_b_tokenized['input_ids'] if isinstance(text_b_tokenized,
                                                                                    dict) else text_b_tokenized)
                            else:
                                text_b_token_ids = batch.get('text_b_token_ids', None)
                        t_probs, _ = mutual_information_denoise(
                            t_logits=t_logits,
                            t_hidden_states=tout.hidden_states[-1],
                            labels=labels,
                            loss_ids=t_loss_ids,
                            input_ids=t_input_ids,
                            temp=kd_temp,
                            mi_threshold=mi_threshold,
                            aspect_token_ids=aspect_token_ids,
                            text_b_token_ids=text_b_token_ids,
                            tokenizer=teacher_tokenizer
                        )
                    else:
                        t_probs = F.softmax(t_logits / kd_temp, dim=-1)

                    teacher_probs_list.append(t_probs)

            outputs = verbalizer.gather_outputs(mlm_out)
            outputs_at_mask = extract_at_mask(outputs=outputs, loss_ids=loss_ids).to(DEVICE_)
            mapped_logits = verbalizer.process_outputs(outputs_at_mask, batch=batch).to(DEVICE_)

            per_sample_ce_raw = F.cross_entropy(mapped_logits, labels, reduction='none')
            per_sample_ce = per_sample_ce_raw
            if explicit_ce_weight != 1.0:
                w = torch.where(implicit_labels == 0,
                                torch.tensor(explicit_ce_weight, device=DEVICE_),
                                torch.tensor(1.0, device=DEVICE_))
                per_sample_ce = per_sample_ce * w

            mask_imp = (implicit_labels == 1)
            mask_exp = ~mask_imp

            feat_s_vec = extract_at_mask(mlm_out.hidden_states[-1], loss_ids).detach()
            stu_logit_t = (mapped_logits / kd_temp).detach()

            def build_state_for_group(mask: torch.Tensor) -> torch.Tensor:
                M = len(teacher_probs_list)
                if (not mask.any()) or M == 0:
                    return torch.zeros((0, M, state_dim), device=DEVICE_)

                with torch.no_grad():
                    y_g = labels[mask]
                    stu_logp_g = F.log_softmax(stu_logit_t[mask], dim=-1)
                    s_ce_vec = per_sample_ce_raw[mask]
                    s_feat_g = feat_s_vec[mask]

                    states = []
                    for i in range(M):
                        p_g = teacher_probs_list[i][mask].detach()
                        t_feat_g = teacher_feats_vecs[i][mask].detach()

                        kl_vec = F.kl_div(
                            stu_logp_g,
                            p_g,
                            reduction='none'
                        ).sum(dim=-1)

                        t_ce_vec = -torch.log(
                            p_g[torch.arange(p_g.size(0), device=DEVICE_), y_g].clamp_min(1e-12)
                        )

                        feat_cos_vec = F.cosine_similarity(
                            t_feat_g,
                            s_feat_g,
                            dim=-1
                        )

                        state_i = torch.stack(
                            [kl_vec, t_ce_vec, s_ce_vec, feat_cos_vec],
                            dim=-1
                        )
                        states.append(state_i)

                    return torch.stack(states, dim=1)

            state_imp = build_state_for_group(mask_imp)
            state_exp = build_state_for_group(mask_exp)

            def group_forward(which: str, policy: nn.Module, state: torch.Tensor, mask: torch.Tensor):
                if not (mask.any() and len(teacher_probs_list) > 0):
                    zero = torch.tensor(0.0, device=DEVICE_)
                    return zero, zero, None, dict(kd=0.0, ce=0.0, reward=0.0)

                t_stack_prob = torch.stack([p[mask] for p in teacher_probs_list], dim=1)

                N_group, M, C = t_stack_prob.shape
                logits_g = mapped_logits[mask]
                ce_vec = per_sample_ce[mask]
                ce_raw_vec = per_sample_ce_raw[mask]

                agent_losses = []
                rewards = []
                fused_probs = []

                for i in range(N_group):
                    state_i = state[i].flatten()

                    if policy is not None:
                        policy_logits = policy(state_i)
                        policy_logits = policy_logits / max(rl_temperature, 1e-6)

                        alpha = F.softplus(policy_logits) + 1e-3
                        dist = torch.distributions.Dirichlet(alpha)

                        weights = dist.sample()
                        log_prob = dist.log_prob(weights)
                        entropy = dist.entropy()
                    else:
                        weights = torch.ones(M, device=DEVICE_) / M
                        log_prob = None
                        entropy = None

                    p_i = torch.einsum('m,mc->c', weights, t_stack_prob[i])
                    fused_probs.append(p_i)

                    stu_logp_i = F.log_softmax(logits_g[i] / kd_temp, dim=-1)
                    kd_i = F.kl_div(
                        stu_logp_i,
                        p_i.detach(),
                        reduction='sum'
                    ) * (kd_temp ** 2)

                    reward_i = -ce_raw_vec[i].detach() + reward_kd_weight * (-kd_i.detach())
                    rewards.append(reward_i)

                    if policy is not None:
                        agent_loss_i = -reward_i * log_prob - entropy_w * entropy
                        agent_losses.append(agent_loss_i)

                fused_probs = torch.stack(fused_probs, dim=0)

                stu_logp_all = F.log_softmax(logits_g / kd_temp, dim=-1)
                kd_loss = F.kl_div(
                    stu_logp_all,
                    fused_probs.detach(),
                    reduction='batchmean'
                ) * (kd_temp ** 2)

                ce_loss = ce_vec.mean()

                agent_loss = None
                if policy is not None and len(agent_losses) > 0:
                    agent_loss = torch.stack(agent_losses).mean()

                reward_mean = torch.stack(rewards).mean() if len(rewards) > 0 else torch.tensor(0.0, device=DEVICE_)

                logs = dict(
                    kd=float(kd_loss.item()),
                    ce=float(ce_loss.item()),
                    reward=float(reward_mean.item())
                )

                return kd_loss, ce_loss, agent_loss, logs

            if use_rl_policy and use_dual_policy:
                policy_imp = rl_policy_imp
                policy_exp = rl_policy_exp
            elif use_rl_policy and not use_dual_policy:
                policy_imp = rl_policy_shared
                policy_exp = rl_policy_shared
            else:
                policy_imp = None
                policy_exp = None

            kd_imp, ce_imp, agent_imp, log_imp = group_forward('imp', policy_imp, state_imp, mask_imp)
            kd_exp, ce_exp, agent_exp, log_exp = group_forward('exp', policy_exp, state_exp, mask_exp)

            if balance_ie_by_loss:
                if mask_imp.any() and mask_exp.any():
                    ce_loss = 0.5 * (ce_imp + ce_exp)
                elif mask_imp.any():
                    ce_loss = ce_imp
                else:
                    ce_loss = ce_exp
            else:
                ce_loss = per_sample_ce.mean()

            if balance_ie_by_loss:
                if mask_imp.any() and mask_exp.any():
                    kd_loss = 0.5 * (kd_imp + kd_exp)
                elif mask_imp.any():
                    kd_loss = kd_imp
                else:
                    kd_loss = kd_exp
            else:
                n_imp = int(mask_imp.sum().item());
                n_exp = int(mask_exp.sum().item())
                if (n_imp + n_exp) > 0:
                    kd_loss = (kd_imp * n_imp + kd_exp * n_exp) / (n_imp + n_exp)
                else:
                    kd_loss = torch.tensor(0.0, device=DEVICE_)

            loss = ce_loss + kd_weight * kd_loss

            if use_amp:
                scaler.scale(loss / grad_accum_steps).backward()
            else:
                (loss / grad_accum_steps).backward()

            def _maybe_backward(x):
                if (x is not None) and torch.is_tensor(x) and x.requires_grad:
                    if use_amp:
                        scaler.scale(x / grad_accum_steps).backward()
                    else:
                        (x / grad_accum_steps).backward()

            if use_rl_policy:
                _maybe_backward(agent_imp)
                _maybe_backward(agent_exp)

            if use_rl_policy:
                if use_dual_policy:
                    if rl_policy_imp is not None:
                        torch.nn.utils.clip_grad_norm_(rl_policy_imp.parameters(), max_norm=1.0)
                    if rl_policy_exp is not None:
                        torch.nn.utils.clip_grad_norm_(rl_policy_exp.parameters(), max_norm=1.0)
                else:
                    if rl_policy_shared is not None:
                        torch.nn.utils.clip_grad_norm_(rl_policy_shared.parameters(), max_norm=1.0)

            def _has_grad(opt):
                for g in opt.param_groups:
                    for p in g['params']:
                        if p.grad is not None:
                            return True
                return False

            if global_steps % grad_accum_steps == 0:
                if use_amp:
                    if _has_grad(optimizer):
                        scaler.step(optimizer)
                    if optimizer_for_verbalizer is not None and _has_grad(optimizer_for_verbalizer):
                        scaler.step(optimizer_for_verbalizer)

                    if use_rl_policy:
                        if use_dual_policy:
                            if rl_optimizer_imp is not None and _has_grad(rl_optimizer_imp):
                                scaler.step(rl_optimizer_imp)
                            if rl_optimizer_exp is not None and _has_grad(rl_optimizer_exp):
                                scaler.step(rl_optimizer_exp)
                        else:
                            if rl_optimizer_shared is not None and _has_grad(rl_optimizer_shared):
                                scaler.step(rl_optimizer_shared)

                    scaler.update()
                else:
                    if _has_grad(optimizer):
                        optimizer.step()
                    if optimizer_for_verbalizer is not None and _has_grad(optimizer_for_verbalizer):
                        optimizer_for_verbalizer.step()
                    if use_rl_policy:
                        if use_dual_policy:
                            if rl_optimizer_imp is not None and _has_grad(rl_optimizer_imp):
                                rl_optimizer_imp.step()
                            if rl_optimizer_exp is not None and _has_grad(rl_optimizer_exp):
                                rl_optimizer_exp.step()
                        else:
                            if rl_optimizer_shared is not None and _has_grad(rl_optimizer_shared):
                                rl_optimizer_shared.step()

                if schedular is not None:
                    schedular.step()

                if use_ema:
                    for name, p in model.named_parameters():
                        if p.requires_grad and name in ema_shadow:
                            ema_shadow[name].mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            batch_total = int(labels.numel())
            batch_correct = int((torch.argmax(mapped_logits, -1) == labels).sum().item())
            total_seen += batch_total
            total_correct += batch_correct
            loss_cum += float(loss.item()) * batch_total

            if global_steps % 100 == 0:
                acc_total = (total_correct / total_seen) if total_seen > 0 else 0.0
                loss_avg = (loss_cum / total_seen) if total_seen > 0 else 0.0
                acc_batch = batch_correct / batch_total if batch_total > 0 else 0.0
                print(f"loss:{loss_avg:.4f} acc:{acc_total:.4f} (batch:{acc_batch:.4f}) "
                      f"| KD[imp:{log_imp['kd']:.4f}, exp:{log_exp['kd']:.4f}] "
                      f"CE[imp:{log_imp['ce']:.4f}, exp:{log_exp['ce']:.4f}] "
                      f"R[imp:{log_imp['reward']:.4f}, exp:{log_exp['reward']:.4f}]")

        if use_ema:
            backup_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad and n in ema_shadow:
                        p.data.copy_(ema_shadow[n])

        val_acc, val_f1, implicit_acc, explicit_acc = evaluate(model, validate_dataloader, verbalizer)

        if use_ema:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad and n in backup_params:
                        p.data.copy_(backup_params[n])

        current_epoch_loss = (loss_cum / max(total_seen, 1))
        print('> epoch loss : {:.4f}'.format(current_epoch_loss))
        print('> val_acc: {:.4f}, val_f1: {:.4f}, val_ISE: {:.4f}, val_ESE: {:.4f}'.format(
            val_acc, val_f1, implicit_acc, explicit_acc))

        if val_acc > max_val_acc and val_f1 > max_val_f1:
            max_val_acc, max_val_f1, max_val_epoch = val_acc, val_f1, i_epoch

    print(f"[Done] Best @ epoch {max_val_epoch}: acc={max_val_acc:.4f}, f1={max_val_f1:.4f}")


def main(args, config):
    train_path, test_path = config['train_data_path'], config['test_data_path']
    train_dataset = PTDataset(path=train_path, implicit_symbol=True)
    test_dataset = PTDataset(path=test_path, implicit_symbol=True)

    examples_map = load_examples_map(config.get('final_reasoning_path', ''))
    explanations_map = load_explanations_map(config.get('final_reasoning_path', ''))

    print("Loading student model...")
    student_model, tokenizer, model_config, WrapClass = load_plm('roberta', config['plm_dir'])
    student_model = student_model.to(DEVICE)

    teachers, teacher_tokenizers, teacher_model_configs, teacher_wrap_classes = load_teacher_models(config)

    wrapped_tokenizer = WrapClass(tokenizer=tokenizer, max_seq_length=config['max_len'])

    teacher_wrapped_tokenizers = {}
    for teacher_name in teachers.keys():
        if teacher_name in teacher_wrap_classes:
            teacher_wrapped_tokenizers[teacher_name] = teacher_wrap_classes[teacher_name](
                tokenizer=teacher_tokenizers[teacher_name],
                max_seq_length=config['max_len']
            )

    manual_template = ManualTemplate(tokenizer=tokenizer, text=config['input_template_text'])

    student_verbalizer = SoftVerbalizer(
        tokenizer=tokenizer,
        model=student_model,
        classes=['negative', 'neutral', 'positive'],
    ).to(DEVICE)

    teacher_verbalizers = {}
    for teacher_name, teacher_model in teachers.items():
        teacher_verbalizers[teacher_name] = SoftVerbalizer(
            tokenizer=teacher_tokenizers[teacher_name],
            model=teacher_model,
            classes=['negative', 'neutral', 'positive'],
        ).to(DEVICE)

    def train_collect_fc(samples):
        try:
            return train_collate_fn(
                samples=samples,
                wrapped_tokenizer=wrapped_tokenizer,
                template=manual_template,
                examples_map=examples_map,
                explanations_map=explanations_map,
                teacher_wrapped_tokenizers=teacher_wrapped_tokenizers,
            )
        except TypeError:
            return train_collate_fn(
                samples=samples,
                wrapped_tokenizer=wrapped_tokenizer,
                template=manual_template,
                examples_map=examples_map,
                explanations_map=explanations_map,
            )

    test_collect_fc = lambda samples: test_collate_fn(
        samples=samples,
        wrapped_tokenizer=wrapped_tokenizer,
        template=manual_template,
    )

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=train_collect_fc
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=test_collect_fc
    )

    if args.do_eval_first:
        zero_acc, zero_f1, zero_implicit_acc, zero_explicit_acc = evaluate(
            model=student_model, validate_dataloader=test_dataloader, verbalizer=student_verbalizer
        )
        print("The performance before training is: ")
        print("ACC:", round(zero_acc, 5), " MF1:", round(zero_f1, 5),
              " ISE:", round(zero_implicit_acc, 5), " ESE:", round(zero_explicit_acc, 5))

    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in student_model.named_parameters() if not any(nd in n for nd in no_decay)],
            'weight_decay': config['weight_decay']
        },
        {
            'params': [p for n, p in student_model.named_parameters() if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0
        },
    ]
    optimizer = AdamW(params=optimizer_grouped_parameters, lr=config['lr'])

    optimizer_grouped_parameters_2 = [
        {'params': student_verbalizer.group_parameters_1, 'lr': config['soft_verbalizer_lr_1']},
        {'params': student_verbalizer.group_parameters_2, 'lr': config['soft_verbalizer_lr_2']}
    ]
    optimizer_for_verbalizer = AdamW(optimizer_grouped_parameters_2)

    if args.do_warmup:
        training_total_steps = config['epoch_num'] * len(train_dataloader)
        num_warmup_steps = int(config['warmup_ratio'] * training_total_steps)
        sched_type = str(config.get('scheduler_type', 'linear')).lower()
        if sched_type == 'cosine':
            schedular = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=training_total_steps
            )
        else:
            schedular = get_linear_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=training_total_steps
            )
    else:
        schedular = None

    train(
        model=student_model,
        teachers=teachers,
        teacher_verbalizers=teacher_verbalizers,
        train_dataloader=train_dataloader,
        validate_dataloader=test_dataloader,
        optimizer=optimizer,
        schedular=schedular,
        verbalizer=student_verbalizer,
        config=config,
        optimizer_for_verbalizer=optimizer_for_verbalizer,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', required=True)
    parser.add_argument('--do_eval_first', action='store_true')
    parser.add_argument('--do_warmup', action='store_true')
    args = parser.parse_args()

    config = read_yaml(path=args.config_path)
    set_seed(config['seed'])

    main(args=args, config=config)
