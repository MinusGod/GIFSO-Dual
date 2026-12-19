"""Suite 1 (NLP): Pretrained BERT-Tiny (LayerNorm-only Transformer) GLUE LoRA Benchmarks.

Supports:
  - SST-2 clean & 20% symmetric training-label noise (locked validation evaluated once after training)
  - 4-Task task-incremental continual GLUE (SST-2 -> MRPC -> RTE -> CoLA) with padding-masked
    functional covariance anchoring and independent task heads
"""

import math
import os
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

from ..lora import active_token_mask, inject_lora
from ..optimizers import COV_VARIANTS, GIFSOOptimizer, SPLIT_VARIANTS

DEFAULT_NLP_MODEL = "prajjwal1/bert-tiny"


def get_device() -> torch.device:
    forced = os.environ.get("GIFSO_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(model_name: str = DEFAULT_NLP_MODEL):
    tok_name = (
        "google-bert/bert-base-uncased"
        if ("bert-tiny" in model_name or model_name.startswith("prajjwal1/bert-"))
        else model_name
    )
    return AutoTokenizer.from_pretrained(tok_name)


class BertLoRAClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, rank: int, alpha: float, track_cov: bool):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.lora_modules = inject_lora(
            self.encoder,
            target_substrings=("query", "key", "value", "attention.output.dense"),
            rank=rank,
            alpha=alpha,
            init_mode="balanced",
            init_scale=1e-2,
            track_cov=track_cov,
        )
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(pooled))


def load_glue_tensors(
    task: str,
    tokenizer,
    max_len: int,
    max_train: int,
    max_val: int,
    seed: int,
    label_noise: float = 0.0,
):
    ds = load_dataset("nyu-mll/glue", task)
    train_raw = ds["train"]
    val_raw = ds["validation"]

    def extract_text(split):
        if task in ("sst2", "cola"):
            return list(split["sentence"]), None
        return list(split["sentence1"]), list(split["sentence2"])

    tr_s1, tr_s2 = extract_text(train_raw)
    tr_y = list(train_raw["label"])
    va_s1, va_s2 = extract_text(val_raw)
    va_y = list(val_raw["label"])

    rng = random.Random(10000 + seed)
    idx = list(range(len(tr_y)))
    rng.shuffle(idx)
    idx = idx[: min(max_train, len(idx))]
    tr_s1 = [tr_s1[i] for i in idx]
    tr_s2 = [tr_s2[i] for i in idx] if tr_s2 is not None else None
    tr_y = [tr_y[i] for i in idx]

    if label_noise > 0.0:
        n_classes = max(tr_y) + 1
        noise_rng = random.Random(55555 + seed)
        noisy_y = []
        for y in tr_y:
            if noise_rng.random() < label_noise:
                choices = [c for c in range(n_classes) if c != y]
                noisy_y.append(noise_rng.choice(choices))
            else:
                noisy_y.append(y)
        tr_y = noisy_y

    va_idx = list(range(len(va_y)))[: min(max_val, len(va_y))]
    va_s1 = [va_s1[i] for i in va_idx]
    va_s2 = [va_s2[i] for i in va_idx] if va_s2 is not None else None
    va_y = [va_y[i] for i in va_idx]

    tr_enc = tokenizer(tr_s1, tr_s2, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
    va_enc = tokenizer(va_s1, va_s2, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
    return (
        tr_enc["input_ids"],
        tr_enc["attention_mask"],
        torch.tensor(tr_y, dtype=torch.long),
        va_enc["input_ids"],
        va_enc["attention_mask"],
        torch.tensor(va_y, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_cls(model, ids, mask, labels, device, batch_size: int = 128) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for i in range(0, len(labels), batch_size):
        b_ids = ids[i : i + batch_size].to(device)
        b_mask = mask[i : i + batch_size].to(device)
        b_y = labels[i : i + batch_size].to(device)
        logits = model(b_ids, b_mask)
        loss_sum += F.cross_entropy(logits, b_y, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == b_y).sum().item()
        total += b_y.numel()
    return correct / max(total, 1), loss_sum / max(total, 1)


def train_single_task(
    variant: str,
    task: str,
    seed: int,
    *,
    model_name: str = DEFAULT_NLP_MODEL,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 6e-3,
    head_lr: float = 2e-3,
    epochs: int = 4,
    batch_size: int = 64,
    max_len: int = 96,
    max_train: int = 2048,
    max_val: int = 872,
    label_noise: float = 0.0,
    shrink_tau: float = 1.0,
    cov_damping: float = 0.25,
    tokenizer=None,
    cached_data=None,
) -> dict:
    device = get_device()
    torch.manual_seed(seed)
    random.seed(seed)
    if tokenizer is None:
        tokenizer = load_tokenizer(model_name)
    if cached_data is None:
        tr_ids, tr_mask, tr_y, va_ids, va_mask, va_y = load_glue_tensors(
            task, tokenizer, max_len, max_train, max_val, seed, label_noise=label_noise
        )
    else:
        tr_ids, tr_mask, tr_y, va_ids, va_mask, va_y = cached_data

    use_cov = variant in COV_VARIANTS
    use_split = variant in SPLIT_VARIANTS

    model = BertLoRAClassifier(model_name, num_labels=2, rank=rank, alpha=alpha, track_cov=use_cov).to(device)
    opt = GIFSOOptimizer(
        model.lora_modules,
        list(model.classifier.parameters()),
        variant=variant,
        lr=lr,
        head_lr=head_lr,
        weight_decay=1e-2,
        momentum=0.85,
        delta=1e-5,
        shrink_tau=shrink_tau,
        cov_damping=cov_damping,
        cov_refresh_every=10,
        rademacher_seed=seed,
    )

    n = len(tr_y)
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    step = 0

    for ep in range(epochs):
        model.train()
        g = torch.Generator().manual_seed(seed * 100 + ep)
        perm = torch.randperm(n, generator=g)
        for s in range(0, n - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            b_ids = tr_ids[idx].to(device)
            b_mask = tr_mask[idx].to(device)
            b_y = tr_y[idx].to(device)

            warm = max(1, int(0.1 * total_steps))
            if step < warm:
                scale_lr = (step + 1) / warm
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                scale_lr = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.set_lr(lr * scale_lr, head_lr=head_lr * scale_lr)

            opt.zero_grad()
            if use_split:
                half = batch_size // 2
                with active_token_mask(model.lora_modules, b_mask[:half]):
                    loss1 = F.cross_entropy(model(b_ids[:half], b_mask[:half]), b_y[:half])
                loss1.backward()
                g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in model.lora_modules]
                head_g1 = [p.grad.clone() for p in model.classifier.parameters() if p.grad is not None]

                opt.zero_grad()
                with active_token_mask(model.lora_modules, b_mask[half:]):
                    loss2 = F.cross_entropy(model(b_ids[half:], b_mask[half:]), b_y[half:])
                loss2.backward()
                split_grads = {}
                for mi, m in enumerate(model.lora_modules):
                    gB1, gA1 = g1[mi]
                    gB2, gA2 = m.lora_B.grad.clone(), m.lora_A.grad.clone()
                    m.lora_B.grad = 0.5 * (gB1 + gB2)
                    m.lora_A.grad = 0.5 * (gA1 + gA2)
                    split_grads[mi] = (gB1, gA1, gB2, gA2)
                for p, hg1 in zip(model.classifier.parameters(), head_g1):
                    if p.grad is not None:
                        p.grad = 0.5 * (hg1 + p.grad)
                opt.step(split_grads=split_grads)
            else:
                with active_token_mask(model.lora_modules, b_mask):
                    loss = F.cross_entropy(model(b_ids, b_mask), b_y)
                loss.backward()
                opt.step()
            step += 1

    final_acc, final_loss = evaluate_cls(model, va_ids, va_mask, va_y, device)
    return {"final_acc": final_acc, "final_loss": final_loss}


def train_continual_4task(
    variant: str,
    seed: int,
    *,
    model_name: str = DEFAULT_NLP_MODEL,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 6e-3,
    head_lr: float = 2e-3,
    epochs_per_task: int = 3,
    batch_size: int = 64,
    max_len: int = 96,
    max_train: int = 1280,
    anchor_strength: float = 3.0,
    shrink_tau: float = 1.0,
    cov_damping: float = 0.25,
    tokenizer=None,
) -> dict:
    """4-Task task-incremental continual GLUE: SST-2 -> MRPC -> RTE -> CoLA."""
    device = get_device()
    torch.manual_seed(seed)
    random.seed(seed)
    if tokenizer is None:
        tokenizer = load_tokenizer(model_name)

    tasks = ("sst2", "mrpc", "rte", "cola")
    data = {
        t: load_glue_tensors(t, tokenizer, max_len, max_train, 512, seed, label_noise=0.0)
        for t in tasks
    }

    use_cov = variant in COV_VARIANTS
    use_split = variant in SPLIT_VARIANTS

    model = BertLoRAClassifier(model_name, num_labels=2, rank=rank, alpha=alpha, track_cov=use_cov).to(device)
    hidden = model.encoder.config.hidden_size
    heads = nn.ModuleDict({t: nn.Linear(hidden, 2).to(device) for t in tasks})
    acc_matrix = [[0.0] * len(tasks) for _ in range(len(tasks))]

    for ti, task in enumerate(tasks):
        tr_ids, tr_mask, tr_y, _, _, _ = data[task]
        model.classifier = heads[task]
        for p in heads.parameters():
            p.requires_grad_(False)
        for p in heads[task].parameters():
            p.requires_grad_(True)

        opt = GIFSOOptimizer(
            model.lora_modules,
            list(heads[task].parameters()),
            variant=variant,
            lr=lr,
            head_lr=head_lr,
            weight_decay=1e-2,
            momentum=0.85,
            delta=1e-5,
            shrink_tau=shrink_tau,
            cov_damping=cov_damping,
            anchor_strength=anchor_strength,
            cov_refresh_every=8,
            rademacher_seed=seed * 100 + ti,
        )

        n = len(tr_y)
        steps_per_epoch = max(1, n // batch_size)
        total_steps = epochs_per_task * steps_per_epoch
        step = 0
        for ep in range(epochs_per_task):
            model.train()
            g = torch.Generator().manual_seed(seed * 1000 + ti * 100 + ep)
            perm = torch.randperm(n, generator=g)
            for s in range(0, n - batch_size + 1, batch_size):
                idx = perm[s : s + batch_size]
                b_ids = tr_ids[idx].to(device)
                b_mask = tr_mask[idx].to(device)
                b_y = tr_y[idx].to(device)
                prog = step / max(1, total_steps)
                scale_lr = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.set_lr(lr * scale_lr, head_lr=head_lr * scale_lr)

                opt.zero_grad()
                if use_split:
                    half = batch_size // 2
                    with active_token_mask(model.lora_modules, b_mask[:half]):
                        F.cross_entropy(model(b_ids[:half], b_mask[:half]), b_y[:half]).backward()
                    g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in model.lora_modules]
                    hg1 = [p.grad.clone() for p in heads[task].parameters() if p.grad is not None]
                    opt.zero_grad()
                    with active_token_mask(model.lora_modules, b_mask[half:]):
                        F.cross_entropy(model(b_ids[half:], b_mask[half:]), b_y[half:]).backward()
                    split_grads = {}
                    for mi, m in enumerate(model.lora_modules):
                        gB1, gA1 = g1[mi]
                        gB2, gA2 = m.lora_B.grad.clone(), m.lora_A.grad.clone()
                        m.lora_B.grad = 0.5 * (gB1 + gB2)
                        m.lora_A.grad = 0.5 * (gA1 + gA2)
                        split_grads[mi] = (gB1, gA1, gB2, gA2)
                    for p, h1 in zip(heads[task].parameters(), hg1):
                        if p.grad is not None:
                            p.grad = 0.5 * (h1 + p.grad)
                    opt.step(split_grads=split_grads)
                else:
                    with active_token_mask(model.lora_modules, b_mask):
                        F.cross_entropy(model(b_ids, b_mask), b_y).backward()
                    opt.step()
                step += 1

        if use_cov:
            for m in model.lora_modules:
                m.snapshot_anchor()

        for tj in range(ti + 1):
            t_eval = tasks[tj]
            _, _, _, va_ids, va_mask, va_y = data[t_eval]
            model.classifier = heads[t_eval]
            acc, _ = evaluate_cls(model, va_ids, va_mask, va_y, device)
            acc_matrix[ti][tj] = acc

    final_row = acc_matrix[-1]
    avg_acc = sum(final_row) / len(tasks)
    forgetting = sum(
        max(acc_matrix[t][j] for t in range(j, len(tasks))) - acc_matrix[-1][j]
        for j in range(len(tasks) - 1)
    ) / (len(tasks) - 1)
    return {
        "avg_acc": avg_acc,
        "forgetting": forgetting,
        "final_per_task": {tasks[j]: round(final_row[j], 4) for j in range(len(tasks))},
    }
