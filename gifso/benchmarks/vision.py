"""Suite 2 (Vision): Pretrained ViT-Tiny-224 (LayerNorm-only) FashionMNIST LoRA Benchmarks.

Supports:
  - Clean & 20% symmetric training-label noise LoRA fine-tuning on FashionMNIST
  - Deterministic per-sample-ID OOD corruption evaluation (Gaussian noise sigma=0.25 & 0.4x contrast)
  - 5-Task Split-FashionMNIST continual learning diagnostic
"""

from contextlib import nullcontext
import gzip
import math
import os
import random
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, logging as hf_logging

from ..lora import inject_lora
from ..optimizers import COV_VARIANTS, GIFSOOptimizer, SPLIT_VARIANTS

hf_logging.set_verbosity_error()

DEFAULT_VISION_MODEL = "WinKawaks/vit-tiny-patch16-224"


def get_device() -> torch.device:
    forced = os.environ.get("GIFSO_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast_ctx(device: torch.device):
    if device.type in ("cuda", "mps"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return nullcontext()


class ViTLoRAClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_labels: int,
        rank: int,
        alpha: float,
        track_cov: bool,
        last_k_layers: int = 6,
    ):
        super().__init__()
        self.vit = AutoModel.from_pretrained(model_name)
        total_layers = self.vit.config.num_hidden_layers
        start_layer = max(0, total_layers - last_k_layers)
        targets = tuple(
            f"layer.{li}.attention.{part}"
            for li in range(start_layer, total_layers)
            for part in ("attention.query", "attention.key", "attention.value", "output.dense")
        )
        self.lora_modules = inject_lora(
            self.vit,
            target_substrings=targets,
            rank=rank,
            alpha=alpha,
            init_mode="balanced",
            init_scale=1e-2,
            track_cov=track_cov,
        )
        hidden = self.vit.config.hidden_size
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vit(pixel_values=pixel_values)
        return self.classifier(out.last_hidden_state[:, 0])


def _preprocess_batch(
    x_1ch: torch.Tensor,
    device: torch.device,
    corruption: str = "clean",
    sample_ids: list[int] | None = None,
) -> torch.Tensor:
    """Upsample (B, 1, 28, 28) -> (B, 3, 224, 224) and apply [-1, 1] normalization.

    Gaussian noise OOD is seeded deterministically per sample_id so corruptions are independent
    of batch size and sample ordering.
    """
    x = x_1ch.to(device)
    if corruption == "noise":
        bsz = x.shape[0]
        ids = sample_ids if sample_ids is not None else list(range(bsz))
        noises = []
        for sid in ids:
            g = torch.Generator(device="cpu").manual_seed(999_000 + int(sid))
            noises.append(torch.randn(x.shape[1:], generator=g))
        noise = torch.stack(noises, dim=0).to(device) * 0.25
        x = torch.clamp(x + noise, 0.0, 1.0)
    elif corruption == "contrast":
        x = torch.clamp((x - 0.5) * 0.4 + 0.5, 0.0, 1.0)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    return (x - 0.5) / 0.5


def _read_idx_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        buf = np.frombuffer(f.read(), dtype=np.uint8).copy().reshape(num, 1, rows, cols)
    return torch.from_numpy(buf).float() / 255.0


def _read_idx_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as f:
        _, num = struct.unpack(">II", f.read(8))
        buf = np.frombuffer(f.read(), dtype=np.uint8).copy().reshape(num)
    return torch.from_numpy(buf).long()


def load_fmnist_raw(data_dir: str | Path | None = None):
    """Load raw FashionMNIST tensors; downloads automatically via torchvision if absent."""
    root = Path(data_dir or os.environ.get("GIFSO_DATA_DIR", "data"))
    raw_dir = root / "FashionMNIST" / "raw"
    needed = (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
    if all((raw_dir / fn).is_file() for fn in needed):
        tr_x = _read_idx_images(raw_dir / needed[0])
        tr_y = _read_idx_labels(raw_dir / needed[1])
        te_x = _read_idx_images(raw_dir / needed[2])
        te_y = _read_idx_labels(raw_dir / needed[3])
        return tr_x, tr_y, te_x, te_y

    from torchvision.datasets import FashionMNIST

    tr_ds = FashionMNIST(root=str(root), train=True, download=True)
    te_ds = FashionMNIST(root=str(root), train=False, download=True)
    tr_x = tr_ds.data.float().unsqueeze(1) / 255.0
    tr_y = tr_ds.targets.long()
    te_x = te_ds.data.float().unsqueeze(1) / 255.0
    te_y = te_ds.targets.long()
    return tr_x, tr_y, te_x, te_y


def load_fmnist_subset(
    max_train: int,
    max_val: int,
    seed: int,
    label_noise: float = 0.0,
    data_dir: str | Path | None = None,
):
    all_tr_x, all_tr_y, all_te_x, all_te_y = load_fmnist_raw(data_dir=data_dir)
    rng = random.Random(30000 + seed)
    tr_idx = list(range(len(all_tr_y)))
    rng.shuffle(tr_idx)
    tr_idx = tr_idx[:max_train]
    tr_x = all_tr_x[tr_idx]
    tr_y_list = [int(all_tr_y[i].item()) for i in tr_idx]
    if label_noise > 0.0:
        nrng = random.Random(77777 + seed)
        tr_y_list = [
            nrng.choice([c for c in range(10) if c != y]) if nrng.random() < label_noise else y
            for y in tr_y_list
        ]
    return tr_x, torch.tensor(tr_y_list, dtype=torch.long), all_te_x[:max_val], all_te_y[:max_val]


@torch.no_grad()
def evaluate_vit(model, x_1ch, y, device, batch_size: int = 64, corruption: str = "clean") -> float:
    model.eval()
    correct = total = 0
    for i in range(0, len(y), batch_size):
        sids = list(range(i, min(i + batch_size, len(y))))
        bx = _preprocess_batch(x_1ch[i : i + batch_size], device, corruption=corruption, sample_ids=sids)
        by = y[i : i + batch_size].to(device)
        with _autocast_ctx(device):
            logits = model(bx)
        correct += (logits.float().argmax(dim=-1) == by).sum().item()
        total += by.numel()
    return correct / max(total, 1)


def train_vision_single(
    variant: str,
    seed: int,
    *,
    model_name: str = DEFAULT_VISION_MODEL,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 6e-3,
    head_lr: float = 3e-3,
    epochs: int = 3,
    batch_size: int = 64,
    max_train: int = 1280,
    max_val: int = 1000,
    label_noise: float = 0.0,
    shrink_tau: float = 1.0,
    cov_damping: float = 0.25,
    data_dir: str | Path | None = None,
    cached_data=None,
) -> dict:
    device = get_device()
    torch.manual_seed(seed)
    random.seed(seed)
    if cached_data is None:
        tr_x, tr_y, te_x, te_y = load_fmnist_subset(
            max_train, max_val, seed, label_noise=label_noise, data_dir=data_dir
        )
    else:
        tr_x, tr_y, te_x, te_y = cached_data

    use_cov = variant in COV_VARIANTS
    use_split = variant in SPLIT_VARIANTS

    model = ViTLoRAClassifier(model_name, num_labels=10, rank=rank, alpha=alpha, track_cov=use_cov).to(device)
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
        cov_refresh_every=8,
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
            bx = _preprocess_batch(tr_x[idx], device)
            by = tr_y[idx].to(device)
            warm = max(1, int(0.1 * total_steps))
            scale_lr = (
                (step + 1) / warm
                if step < warm
                else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            )
            opt.set_lr(lr * scale_lr, head_lr=head_lr * scale_lr)

            opt.zero_grad()
            if use_split:
                half = batch_size // 2
                with _autocast_ctx(device):
                    loss1 = F.cross_entropy(model(bx[:half]).float(), by[:half])
                loss1.backward()
                g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in model.lora_modules]
                hg1 = [p.grad.clone() for p in model.classifier.parameters() if p.grad is not None]
                opt.zero_grad()
                with _autocast_ctx(device):
                    loss2 = F.cross_entropy(model(bx[half:]).float(), by[half:])
                loss2.backward()
                split_grads = {}
                for mi, m in enumerate(model.lora_modules):
                    gB1, gA1 = g1[mi]
                    gB2, gA2 = m.lora_B.grad.clone(), m.lora_A.grad.clone()
                    m.lora_B.grad = 0.5 * (gB1 + gB2)
                    m.lora_A.grad = 0.5 * (gA1 + gA2)
                    split_grads[mi] = (gB1, gA1, gB2, gA2)
                for p, h1 in zip(model.classifier.parameters(), hg1):
                    if p.grad is not None:
                        p.grad = 0.5 * (h1 + p.grad)
                opt.step(split_grads=split_grads)
            else:
                with _autocast_ctx(device):
                    loss = F.cross_entropy(model(bx).float(), by)
                loss.backward()
                opt.step()
            step += 1

    id_acc = evaluate_vit(model, te_x, te_y, device, corruption="clean")
    ood_noise = evaluate_vit(model, te_x, te_y, device, corruption="noise")
    ood_contrast = evaluate_vit(model, te_x, te_y, device, corruption="contrast")
    return {
        "id_acc": id_acc,
        "ood_acc": 0.5 * (ood_noise + ood_contrast),
        "ood_noise": ood_noise,
        "ood_contrast": ood_contrast,
    }


def train_vision_continual_5task(
    variant: str,
    seed: int,
    *,
    model_name: str = DEFAULT_VISION_MODEL,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 6e-3,
    head_lr: float = 3e-3,
    epochs_per_task: int = 2,
    batch_size: int = 64,
    max_per_task_train: int = 640,
    max_per_task_val: int = 200,
    anchor_strength: float = 3.0,
    shrink_tau: float = 1.0,
    cov_damping: float = 0.25,
    data_dir: str | Path | None = None,
) -> dict:
    """5-Task Split-FashionMNIST sequential continual LoRA diagnostic."""
    device = get_device()
    torch.manual_seed(seed)
    random.seed(seed)
    all_tr_x, all_tr_y, all_te_x, all_te_y = load_fmnist_raw(data_dir=data_dir)

    tr_by_cls = {c: (all_tr_y == c).nonzero(as_tuple=True)[0].tolist() for c in range(10)}
    te_by_cls = {c: (all_te_y == c).nonzero(as_tuple=True)[0].tolist() for c in range(10)}

    task_data = []
    rng = random.Random(40000 + seed)
    for ti in range(5):
        c0, c1 = 2 * ti, 2 * ti + 1
        tr_idx = tr_by_cls[c0][: max_per_task_train // 2] + tr_by_cls[c1][: max_per_task_train // 2]
        rng.shuffle(tr_idx)
        tr_x = all_tr_x[tr_idx]
        tr_y = (all_tr_y[tr_idx] == c1).long()
        te_idx = te_by_cls[c0][: max_per_task_val // 2] + te_by_cls[c1][: max_per_task_val // 2]
        te_x = all_te_x[te_idx]
        te_y = (all_te_y[te_idx] == c1).long()
        task_data.append((tr_x, tr_y, te_x, te_y))

    use_cov = variant in COV_VARIANTS
    use_split = variant in SPLIT_VARIANTS

    model = ViTLoRAClassifier(model_name, num_labels=2, rank=rank, alpha=alpha, track_cov=use_cov).to(device)
    hidden = model.vit.config.hidden_size
    heads = nn.ModuleList([nn.Linear(hidden, 2).to(device) for _ in range(5)])
    acc_matrix = [[0.0] * 5 for _ in range(5)]

    for ti in range(5):
        tr_x, tr_y, _, _ = task_data[ti]
        model.classifier = heads[ti]
        for p in heads.parameters():
            p.requires_grad_(False)
        for p in heads[ti].parameters():
            p.requires_grad_(True)

        opt = GIFSOOptimizer(
            model.lora_modules,
            list(heads[ti].parameters()),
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
                bx = _preprocess_batch(tr_x[idx], device)
                by = tr_y[idx].to(device)
                prog = step / max(1, total_steps)
                scale_lr = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.set_lr(lr * scale_lr, head_lr=head_lr * scale_lr)

                opt.zero_grad()
                if use_split:
                    half = batch_size // 2
                    with _autocast_ctx(device):
                        loss1 = F.cross_entropy(model(bx[:half]).float(), by[:half])
                    loss1.backward()
                    g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in model.lora_modules]
                    hg1 = [p.grad.clone() for p in heads[ti].parameters() if p.grad is not None]
                    opt.zero_grad()
                    with _autocast_ctx(device):
                        loss2 = F.cross_entropy(model(bx[half:]).float(), by[half:])
                    loss2.backward()
                    split_grads = {}
                    for mi, m in enumerate(model.lora_modules):
                        gB1, gA1 = g1[mi]
                        gB2, gA2 = m.lora_B.grad.clone(), m.lora_A.grad.clone()
                        m.lora_B.grad = 0.5 * (gB1 + gB2)
                        m.lora_A.grad = 0.5 * (gA1 + gA2)
                        split_grads[mi] = (gB1, gA1, gB2, gA2)
                    for p, h1 in zip(heads[ti].parameters(), hg1):
                        if p.grad is not None:
                            p.grad = 0.5 * (h1 + p.grad)
                    opt.step(split_grads=split_grads)
                else:
                    with _autocast_ctx(device):
                        loss = F.cross_entropy(model(bx).float(), by)
                    loss.backward()
                    opt.step()
                step += 1

        if use_cov:
            for m in model.lora_modules:
                m.snapshot_anchor()

        for tj in range(ti + 1):
            _, _, te_x, te_y = task_data[tj]
            model.classifier = heads[tj]
            acc_matrix[ti][tj] = evaluate_vit(model, te_x, te_y, device)

    avg_acc = sum(acc_matrix[-1]) / 5.0
    forgetting = sum(max(acc_matrix[t][j] for t in range(j, 5)) - acc_matrix[-1][j] for j in range(4)) / 4.0
    return {"avg_acc": avg_acc, "forgetting": forgetting, "final_per_task": [round(x, 4) for x in acc_matrix[-1]]}
