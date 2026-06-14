#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aligned ImageNet-100 supplementary experiments for SFD/HiLo paper.

What this script covers:
1) Additional PEFT baselines on ImageNet-100: AdaptFormer and SSF.
2) ImageNet-100-C / ImageNet-C-style on-the-fly corruption evaluation.
3) Main-table-aligned metrics: ImageNet-100 clean/noisy val acc, ImageNet-C mean/per-corruption,
   LFER, SpecDist, FeatureSim, throughput, total params, trainable params, optional GFLOPs.
4) SFD sensitivity analysis for alpha and lambda using full-spectrum frequency consistency loss.

Default project root:
/root/autodl-tmp/Paper_Project

Expected data path:
/root/autodl-tmp/Paper_Project/data/imagenet100/imagenet100

Expected ViT weight:
/root/autodl-tmp/Paper_Project/weights/ViT-B_16-224.npz
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.fft
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    import timm
except ImportError as e:
    raise ImportError("Missing timm. Install with: pip install timm==0.9.12") from e


# -------------------------
# Basic utilities
# -------------------------

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]

METHODS_BASELINE = ["AdaptFormer", "SSF"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_project_root(explicit_root: Optional[str] = None) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    default = Path("/root/autodl-tmp/Paper_Project")
    if default.exists():
        return default
    # Walk upward from the current script location.
    cur = Path(__file__).resolve()
    for p in [cur] + list(cur.parents):
        if (p / "weights").exists() and (p / "models").exists():
            return p
    raise FileNotFoundError("Cannot locate Paper_Project. Pass --project-root /root/autodl-tmp/Paper_Project")


def count_params(model: nn.Module) -> Tuple[float, float]:
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total, trainable


def save_trainable_state(model: nn.Module, path: Path) -> None:
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
    torch.save(state, path)


def load_trainable_state(model: nn.Module, path: Path, device: torch.device) -> None:
    state = torch.load(path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"[warn] Unexpected keys while loading {path.name}: {unexpected[:5]}...")


def write_json(path: Path, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# -------------------------
# Frequency metrics and loss
# -------------------------

class FrequencyProbe:
    """LFER / SpecDist / FeatureSim computed on ViT token features.

    LFER uses the same practical rFFT rectangular low-frequency region as the user's
    historical code: [0:floor(H*ratio), 0:floor(W_rfft*ratio)].
    """

    def __init__(self, low_ratio: float = 0.25, eps: float = 1e-6):
        self.low_ratio = low_ratio
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.lfer: List[float] = []
        self.spec_dist: List[float] = []
        self.feat_sim: List[float] = []

    @staticmethod
    def _tokens_to_2d(x: torch.Tensor) -> torch.Tensor:
        # x: B, N, C. Remove CLS if needed.
        b, n, c = x.shape
        h = int(math.sqrt(n))
        if h * h != n:
            h = int(math.sqrt(n - 1))
            if h * h == n - 1:
                x = x[:, 1:, :]
            else:
                raise ValueError(f"Cannot reshape token length {n} into square grid.")
        return x.transpose(1, 2).reshape(b, c, h, h)

    def _amplitude(self, x: torch.Tensor) -> torch.Tensor:
        x2d = self._tokens_to_2d(x)
        return torch.abs(torch.fft.rfft2(x2d, norm="ortho"))

    def update(self, clean_feat: torch.Tensor, noisy_feat: torch.Tensor) -> None:
        with torch.no_grad():
            amp_c = self._amplitude(clean_feat)
            amp_n = self._amplitude(noisy_feat)
            power_c = amp_c ** 2
            h, w = power_c.shape[-2], power_c.shape[-1]
            h_cut = max(1, int(h * self.low_ratio))
            w_cut = max(1, int(w * self.low_ratio))
            low_energy = torch.sum(power_c[..., :h_cut, :w_cut])
            total_energy = torch.sum(power_c)
            self.lfer.append((low_energy / (total_energy + 1e-8)).item())

            log_c = torch.log(torch.clamp(amp_c, min=self.eps))
            log_n = torch.log(torch.clamp(amp_n, min=self.eps))
            self.spec_dist.append(torch.mean((log_c - log_n) ** 2).item())

            c_flat = clean_feat.reshape(clean_feat.shape[0], -1)
            n_flat = noisy_feat.reshape(noisy_feat.shape[0], -1)
            sim = torch.nn.functional.cosine_similarity(c_flat, n_flat).mean()
            self.feat_sim.append(sim.item())

    def averages(self) -> Dict[str, float]:
        return {
            "lfer": float(np.mean(self.lfer)) if self.lfer else np.nan,
            "spec_dist": float(np.mean(self.spec_dist)) if self.spec_dist else np.nan,
            "feat_sim": float(np.mean(self.feat_sim)) if self.feat_sim else np.nan,
        }


class FullSpectrumFrequencyConsistencyLoss(nn.Module):
    """Full-spectrum log-amplitude consistency loss.

    This matches the revised manuscript plan: no high-pass mask is used.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.criterion = nn.MSELoss()

    @staticmethod
    def _tokens_to_2d(x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = int(math.sqrt(n))
        if h * h != n:
            h = int(math.sqrt(n - 1))
            if h * h == n - 1:
                x = x[:, 1:, :]
            else:
                raise ValueError(f"Cannot reshape token length {n} into square grid.")
        return x.transpose(1, 2).reshape(b, c, h, h)

    def forward(self, clean_feat: torch.Tensor, noisy_feat: torch.Tensor) -> torch.Tensor:
        clean_2d = self._tokens_to_2d(clean_feat)
        noisy_2d = self._tokens_to_2d(noisy_feat)
        clean_amp = torch.abs(torch.fft.rfft2(clean_2d, norm="ortho"))
        noisy_amp = torch.abs(torch.fft.rfft2(noisy_2d, norm="ortho"))
        clean_log = torch.log(torch.clamp(clean_amp, min=self.eps))
        noisy_log = torch.log(torch.clamp(noisy_amp, min=self.eps))
        return self.criterion(clean_log, noisy_log)


# -------------------------
# PEFT models
# -------------------------

class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck_dim: int = 64, scale_init: float = 1.0):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, dim)
        self.scale = nn.Parameter(torch.ones(1) * scale_init)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.act(self.down(x)))


class BaseViTPEFT(nn.Module):
    def __init__(self, vit: nn.Module, num_classes: int = 100):
        super().__init__()
        self.vit = vit
        self.embed_dim = getattr(vit, "embed_dim", 768)
        self.head = nn.Linear(self.embed_dim, num_classes)
        for p in self.vit.parameters():
            p.requires_grad = False

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        f = self.vit.patch_embed(x)
        cls = self.vit.cls_token.expand(f.shape[0], -1, -1)
        f = torch.cat((cls, f), dim=1) + self.vit.pos_embed
        if hasattr(self.vit, "pos_drop"):
            f = self.vit.pos_drop(f)
        return f

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        logits = self.head(feat[:, 0])
        return feat, logits


class AdaptFormerModel(BaseViTPEFT):
    """AdaptFormer-style per-block adapter branch.

    The frozen ViT block is followed by a trainable bottleneck adapter branch.
    """

    def __init__(self, vit: nn.Module, num_classes: int = 100, bottleneck_dim: int = 64):
        super().__init__(vit, num_classes=num_classes)
        self.adapters = nn.ModuleList([
            BottleneckAdapter(self.embed_dim, bottleneck_dim=bottleneck_dim, scale_init=1.0)
            for _ in range(len(self.vit.blocks))
        ])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._embed(x)
        for blk, adapter in zip(self.vit.blocks, self.adapters):
            x = blk(x)
            x = x + adapter(x)
        x = self.vit.norm(x)
        return x


class SSFModel(BaseViTPEFT):
    """SSF-style scale-and-shift tuning after each frozen ViT block."""

    def __init__(self, vit: nn.Module, num_classes: int = 100):
        super().__init__(vit, num_classes=num_classes)
        n_blocks = len(self.vit.blocks)
        self.scales = nn.ParameterList([nn.Parameter(torch.ones(1, 1, self.embed_dim)) for _ in range(n_blocks)])
        self.shifts = nn.ParameterList([nn.Parameter(torch.zeros(1, 1, self.embed_dim)) for _ in range(n_blocks)])
        self.final_scale = nn.Parameter(torch.ones(1, 1, self.embed_dim))
        self.final_shift = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._embed(x)
        for blk, scale, shift in zip(self.vit.blocks, self.scales, self.shifts):
            x = blk(x)
            x = x * scale + shift
        x = self.vit.norm(x)
        x = x * self.final_scale + self.final_shift
        return x


class LocalHiLo(nn.Module):
    """Fallback HiLo implementation used only if project models.adapter cannot be imported."""

    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 2, alpha: float = 0.5):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.num_heads_lo = int(num_heads * alpha)
        self.num_heads_hi = num_heads - self.num_heads_lo
        if self.num_heads_lo <= 0 or self.num_heads_hi <= 0:
            raise ValueError(f"Invalid alpha={alpha} for num_heads={num_heads}.")
        self.scale = self.head_dim ** -0.5
        self.qkv_hi = nn.Linear(dim, self.num_heads_hi * self.head_dim * 3)
        self.q_lo = nn.Linear(dim, self.num_heads_lo * self.head_dim)
        self.kv_lo = nn.Linear(dim, self.num_heads_lo * self.head_dim * 2)
        self.pool = nn.AvgPool2d(kernel_size=window_size, stride=window_size)
        self.proj = nn.Linear(dim, dim)

    @staticmethod
    def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
        b, h, w, c = x.shape
        x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)

    @staticmethod
    def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
        b = int(windows.shape[0] / (h * w / window_size / window_size))
        x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        x_spatial = x.view(b, h, w, c)
        x_win = self._window_partition(x_spatial, self.window_size).view(-1, self.window_size * self.window_size, c)
        qkv = self.qkv_hi(x_win).reshape(x_win.shape[0], x_win.shape[1], 3, self.num_heads_hi, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out_hi = (attn @ v).transpose(1, 2).reshape(x_win.shape[0], x_win.shape[1], -1)
        out_hi = out_hi.view(-1, self.window_size, self.window_size, self.num_heads_hi * self.head_dim)
        out_hi = self._window_reverse(out_hi, self.window_size, h, w).view(b, n, -1)

        q_lo = self.q_lo(x).reshape(b, n, self.num_heads_lo, self.head_dim).permute(0, 2, 1, 3)
        pooled = self.pool(x_spatial.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(b, -1, c)
        kv = self.kv_lo(pooled).reshape(b, -1, 2, self.num_heads_lo, self.head_dim).permute(2, 0, 3, 1, 4)
        k_lo, v_lo = kv[0], kv[1]
        attn_lo = (q_lo @ k_lo.transpose(-2, -1)) * self.scale
        attn_lo = attn_lo.softmax(dim=-1)
        out_lo = (attn_lo @ v_lo).transpose(1, 2).reshape(b, n, -1)
        return self.proj(torch.cat([out_hi, out_lo], dim=-1))


class LocalHiLoAdapter(nn.Module):
    def __init__(self, in_dim: int = 768, bottleneck_dim: int = 64, num_heads: int = 8, window_size: int = 2, alpha: float = 0.5):
        super().__init__()
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.hilo = LocalHiLo(bottleneck_dim, num_heads=num_heads, window_size=window_size, alpha=alpha)
        self.up = nn.Linear(bottleneck_dim, in_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.down(x))
        b, n, c = x.shape
        h = int(math.sqrt(n - 1)) if int(math.sqrt(n)) ** 2 != n else int(math.sqrt(n))
        if h * h == n - 1:
            cls, spatial = x[:, :1, :], x[:, 1:, :]
            out = self.hilo(spatial, h, h)
            x = torch.cat([cls, out], dim=1)
        elif h * h == n:
            x = self.hilo(x, h, h)
        else:
            raise ValueError(f"Cannot parse token length {n}")
        return res + self.up(x)


class SFDModel(BaseViTPEFT):
    def __init__(self, vit: nn.Module, num_classes: int = 100, bottleneck_dim: int = 64,
                 num_heads: int = 8, alpha: float = 0.5, project_root: Optional[Path] = None):
        super().__init__(vit, num_classes=num_classes)
        adapter_cls = None
        if project_root is not None:
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            try:
                from models.adapter import HiLoAdapter as ProjectHiLoAdapter  # type: ignore
                adapter_cls = ProjectHiLoAdapter
            except Exception as e:
                print(f"[warn] Cannot import project HiLoAdapter, using local fallback. Reason: {e}")
        if adapter_cls is not None:
            self.adapter = adapter_cls(768, bottleneck_dim=bottleneck_dim, num_heads=num_heads, alpha=alpha)
        else:
            self.adapter = LocalHiLoAdapter(768, bottleneck_dim=bottleneck_dim, num_heads=num_heads, alpha=alpha)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._embed(x)
        x = self.vit.blocks(x)
        x = self.vit.norm(x)
        return self.adapter(x)


# -------------------------
# Data
# -------------------------

@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    base_dataset: datasets.ImageFolder
    train_indices: Sequence[int]
    val_indices: Sequence[int]
    num_classes: int


def build_data(project_root: Path, batch_size: int, workers: int, seed: int,
               image_size: int = 224) -> DataBundle:
    data_root = project_root / "data" / "imagenet100" / "imagenet100"
    if not data_root.exists():
        raise FileNotFoundError(f"ImageNet-100 path not found: {data_root}")
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    full_ds = datasets.ImageFolder(str(data_root), transform=transform)
    n = len(full_ds)
    train_size = int(0.9 * n)
    val_size = n - train_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_size, val_size], generator=generator)
    train_indices = train_ds.indices
    val_indices = val_ds.indices
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return DataBundle(train_loader, val_loader, full_ds, train_indices, val_indices, len(full_ds.classes))


class ImageNet100CorruptionDataset(Dataset):
    def __init__(self, base_dataset: datasets.ImageFolder, indices: Sequence[int], corruption: str,
                 severity: int, image_size: int = 224, max_samples: int = 0):
        try:
            from imagecorruptions import corrupt
        except ImportError as e:
            raise ImportError("Missing imagecorruptions. Install with: pip install imagecorruptions scikit-image") from e
        self.corrupt = corrupt
        self.base_dataset = base_dataset
        self.indices = list(indices)
        if max_samples and max_samples > 0:
            self.indices = self.indices[:max_samples]
        self.corruption = corruption
        self.severity = severity
        self.pre = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.CenterCrop(image_size)])
        self.post = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[item]
        path, label = self.base_dataset.samples[real_idx]
        img = Image.open(path).convert("RGB")
        img = self.pre(img)
        arr = np.asarray(img).astype(np.uint8)
        arr_c = self.corrupt(arr, corruption_name=self.corruption, severity=self.severity)
        img_c = Image.fromarray(arr_c.astype(np.uint8))
        return self.post(img_c), label


# -------------------------
# Model factory
# -------------------------

def create_vit(project_root: Path, num_classes: int = 100) -> nn.Module:
    weights = project_root / "weights" / "ViT-B_16-224.npz"
    if not weights.exists():
        raise FileNotFoundError(f"ViT-B weight not found: {weights}")
    vit = timm.create_model("vit_base_patch16_224", pretrained=False, checkpoint_path=str(weights))
    return vit


def create_peft_model(method: str, project_root: Path, num_classes: int, args) -> nn.Module:
    vit = create_vit(project_root, num_classes=num_classes)
    if method == "AdaptFormer":
        return AdaptFormerModel(vit, num_classes=num_classes, bottleneck_dim=args.bottleneck_dim)
    if method == "SSF":
        return SSFModel(vit, num_classes=num_classes)
    if method == "SFD":
        return SFDModel(
            vit, num_classes=num_classes, bottleneck_dim=args.bottleneck_dim,
            num_heads=args.num_heads, alpha=args.alpha, project_root=project_root,
        )
    raise ValueError(f"Unsupported method: {method}")


def checkpoint_path(results_root: Path, method: str, tag: str = "best") -> Path:
    return results_root / "checkpoints" / f"{method}_{tag}.pth"


# -------------------------
# Training and evaluation
# -------------------------

@torch.no_grad()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device,
                 noise_std: float = 0.1, low_ratio: float = 0.25) -> Dict[str, float]:
    model.eval()
    probe = FrequencyProbe(low_ratio=low_ratio)
    clean_correct = 0
    noisy_correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc="Eval val", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        noisy = imgs + torch.randn_like(imgs) * noise_std
        clean_feat, clean_logits = model(imgs)
        noisy_feat, noisy_logits = model(noisy)
        clean_correct += (clean_logits.argmax(1) == labels).sum().item()
        noisy_correct += (noisy_logits.argmax(1) == labels).sum().item()
        total += labels.numel()
        probe.update(clean_feat, noisy_feat)
    out = probe.averages()
    out.update({
        "imagenet100_clean_acc": 100.0 * clean_correct / max(total, 1),
        "imagenet100_noisy_acc": 100.0 * noisy_correct / max(total, 1),
    })
    return out


def train_one(method: str, model: nn.Module, data: DataBundle, device: torch.device,
              results_root: Path, args, tag: str = "best") -> Dict[str, float]:
    model.to(device)
    total_params, trainable_params = count_params(model)
    print(f"\n=== Training {method} | total={total_params:.3f}M trainable={trainable_params:.3f}M ===")

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    freq_loss_fn = FullSpectrumFrequencyConsistencyLoss(eps=args.freq_eps)
    history = []
    best_metric = -1.0
    best_row: Dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, ce_losses, freq_losses = [], [], []
        pbar = tqdm(data.train_loader, desc=f"{method} Ep {epoch}/{args.epochs}", leave=False)
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            noisy = imgs + torch.randn_like(imgs) * args.noise_std

            optimizer.zero_grad(set_to_none=True)
            if method == "SFD" and args.lambda_freq > 0:
                clean_feat = model.extract_features(imgs)
                noisy_feat, logits = model(noisy)
                loss_ce = ce_loss(logits, labels)
                loss_freq = freq_loss_fn(clean_feat, noisy_feat)
                loss = loss_ce + args.lambda_freq * loss_freq
            else:
                _, logits = model(noisy)
                loss_ce = ce_loss(logits, labels)
                loss_freq = torch.tensor(0.0, device=device)
                loss = loss_ce
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            ce_losses.append(float(loss_ce.item()))
            freq_losses.append(float(loss_freq.item()))
            pbar.set_postfix(loss=np.mean(losses[-20:]))

        metrics = evaluate_val(model, data.val_loader, device, noise_std=args.noise_std, low_ratio=args.lfer_low_ratio)
        row = {
            "method": method,
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "ce_loss": float(np.mean(ce_losses)),
            "freq_loss": float(np.mean(freq_losses)),
            "lambda_freq": float(args.lambda_freq if method == "SFD" else 0.0),
            "alpha": float(args.alpha if method == "SFD" else np.nan),
            "num_heads": int(args.num_heads if method == "SFD" else 0),
            "lfer_low_ratio": float(args.lfer_low_ratio),
            "total_params_m": total_params,
            "trainable_params_m": trainable_params,
            **metrics,
        }
        history.append(row)
        log_path = results_root / "logs" / f"{method}_{tag}_log.csv"
        pd.DataFrame(history).to_csv(log_path, index=False)

        score = row["imagenet100_noisy_acc"]
        status = ""
        if score > best_metric:
            best_metric = score
            best_row = row.copy()
            save_trainable_state(model, checkpoint_path(results_root, method, tag=tag),)
            status = " -- saved"
        print(
            f"{method} Ep {epoch:03d} | clean={row['imagenet100_clean_acc']:.2f} | "
            f"noisy={row['imagenet100_noisy_acc']:.2f} | LFER={row['lfer']:.4f} | "
            f"SpecDist={row['spec_dist']:.4f} | FeatSim={row['feat_sim']:.4f}{status}"
        )

    pd.DataFrame(history).to_csv(results_root / "logs" / f"{method}_{tag}_log.csv", index=False)
    return best_row


@torch.no_grad()
def evaluate_imagenet_c(methods: Sequence[str], project_root: Path, results_root: Path, args) -> pd.DataFrame:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_data(project_root, args.batch_size, args.workers, args.seed, image_size=args.image_size)
    rows = []
    for method in methods:
        model = create_peft_model(method, project_root, data.num_classes, args).to(device)
        ckpt = checkpoint_path(results_root, method, tag="best")
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found for {method}: {ckpt}")
        load_trainable_state(model, ckpt, device)
        model.eval()
        row = {"method": method, "severity": args.severity, "max_samples": args.max_samples}
        accs = []
        for corruption in CORRUPTIONS:
            ds = ImageNet100CorruptionDataset(
                data.base_dataset, data.val_indices, corruption=corruption, severity=args.severity,
                image_size=args.image_size, max_samples=args.max_samples,
            )
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
            correct = 0
            total = 0
            for imgs, labels in tqdm(loader, desc=f"{method} {corruption}", leave=False):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                _, logits = model(imgs)
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.numel()
            acc = 100.0 * correct / max(total, 1)
            row[corruption] = acc
            accs.append(acc)
            print(f"{method} | {corruption}: {acc:.2f}%")
        row["imagenet_c_mean"] = float(np.mean(accs))
        rows.append(row)
        del model
        torch.cuda.empty_cache()
        gc.collect()
    df = pd.DataFrame(rows)
    out = results_root / "tables" / f"imagenet100c_s{args.severity}_aligned.csv"
    df.to_csv(out, index=False)
    print(f"Saved ImageNet-100-C table to: {out}")
    return df


@torch.no_grad()
def measure_efficiency(methods: Sequence[str], project_root: Path, results_root: Path, args) -> pd.DataFrame:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_data(project_root, args.batch_size, args.workers, args.seed, image_size=args.image_size)
    rows = []
    for method in methods:
        model = create_peft_model(method, project_root, data.num_classes, args).to(device)
        ckpt = checkpoint_path(results_root, method, tag="best")
        if ckpt.exists():
            load_trainable_state(model, ckpt, device)
        model.eval()
        total_params, trainable_params = count_params(model)

        # Throughput
        warmup = args.throughput_warmup
        max_batches = args.throughput_batches
        total_images = 0
        start = None
        for i, (imgs, _) in enumerate(tqdm(data.val_loader, desc=f"Throughput {method}", leave=False)):
            imgs = imgs.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i == warmup:
                start = time.perf_counter()
                total_images = 0
            _ = model(imgs)
            if i >= warmup:
                total_images += imgs.shape[0]
            if i >= warmup + max_batches - 1:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start if start is not None else np.nan
        throughput = total_images / elapsed if elapsed and elapsed > 0 else np.nan

        # Optional GFLOPs with thop.
        gflops = np.nan
        try:
            from thop import profile
            dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
            macs, _ = profile(model, inputs=(dummy,), verbose=False)
            gflops = float(macs * 2 / 1e9)  # MACs -> rough FLOPs
        except Exception as e:
            print(f"[warn] GFLOPs for {method} unavailable. Install thop if needed. Reason: {e}")

        row = {
            "method": method,
            "total_params_m": total_params,
            "trainable_params_m": trainable_params,
            "throughput_images_s": throughput,
            "gflops_thop_rough": gflops,
            "batch_size": args.batch_size,
            "device": str(device),
        }
        rows.append(row)
        print(f"{method} | throughput={throughput:.2f} img/s | params={trainable_params:.3f}M trainable")
        del model
        torch.cuda.empty_cache()
        gc.collect()
    df = pd.DataFrame(rows)
    out = results_root / "tables" / "efficiency_aligned.csv"
    df.to_csv(out, index=False)
    print(f"Saved efficiency table to: {out}")
    return df


def train_baselines(methods: Sequence[str], project_root: Path, results_root: Path, args) -> pd.DataFrame:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_data(project_root, args.batch_size, args.workers, args.seed, image_size=args.image_size)
    rows = []
    for method in methods:
        model = create_peft_model(method, project_root, data.num_classes, args)
        row = train_one(method, model, data, device, results_root, args, tag="best")
        rows.append(row)
        del model
        torch.cuda.empty_cache()
        gc.collect()
    df = pd.DataFrame(rows)
    out = results_root / "tables" / "summary_baseline_train_aligned.csv"
    df.to_csv(out, index=False)
    print(f"Saved baseline train summary to: {out}")
    return df


def run_sensitivity(project_root: Path, results_root: Path, args) -> pd.DataFrame:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_data(project_root, args.batch_size, args.workers, args.seed, image_size=args.image_size)
    rows = []
    if args.sweep == "alpha":
        values = [float(v) for v in args.alpha_values.split(",")]
    elif args.sweep == "lambda":
        values = [float(v) for v in args.lambda_values.split(",")]
    else:
        raise ValueError("--sweep must be alpha or lambda")

    for v in values:
        if args.sweep == "alpha":
            args.alpha = v
            tag = f"alpha_{v:g}"
        else:
            args.lambda_freq = v
            tag = f"lambda_{v:g}"
        method = "SFD"
        model = create_peft_model(method, project_root, data.num_classes, args)
        row = train_one(method, model, data, device, results_root, args, tag=tag)
        row["sweep"] = args.sweep
        row["sweep_value"] = v
        rows.append(row)
        del model
        torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(rows)
    out = results_root / "tables" / f"summary_sensitivity_{args.sweep}_aligned.csv"
    df.to_csv(out, index=False)
    print(f"Saved sensitivity summary to: {out}")
    return df


def collect_main_table(results_root: Path, args) -> pd.DataFrame:
    train_path = results_root / "tables" / "summary_baseline_train_aligned.csv"
    eff_path = results_root / "tables" / "efficiency_aligned.csv"
    c_path = results_root / "tables" / f"imagenet100c_s{args.severity}_aligned.csv"
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    train_df = pd.read_csv(train_path)
    out_df = train_df.copy()
    if c_path.exists():
        c_df = pd.read_csv(c_path)[["method", "imagenet_c_mean"]]
        out_df = out_df.merge(c_df, on="method", how="left")
    if eff_path.exists():
        eff_df = pd.read_csv(eff_path)[["method", "throughput_images_s", "gflops_thop_rough", "total_params_m", "trainable_params_m"]]
        # Avoid duplicate param columns from train summary.
        out_df = out_df.drop(columns=[c for c in ["total_params_m", "trainable_params_m"] if c in out_df.columns])
        out_df = out_df.merge(eff_df, on="method", how="left")
    # Manuscript-friendly column order.
    preferred = [
        "method", "imagenet100_clean_acc", "imagenet100_noisy_acc", "imagenet_c_mean",
        "lfer", "spec_dist", "feat_sim", "throughput_images_s", "gflops_thop_rough",
        "total_params_m", "trainable_params_m", "lfer_low_ratio",
    ]
    cols = [c for c in preferred if c in out_df.columns] + [c for c in out_df.columns if c not in preferred]
    out_df = out_df[cols]
    out = results_root / "tables" / "MAIN_TABLE_AdaptFormer_SSF_aligned.csv"
    out_df.to_csv(out, index=False)
    print(f"Saved final aligned table to: {out}")
    print(out_df.to_string(index=False))
    return out_df


# -------------------------
# CLI
# -------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aligned supplementary experiments on ImageNet-100.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--stage", type=str, default="train_baselines",
                        choices=["train_baselines", "eval_c", "efficiency", "sensitivity", "collect", "all"])
    parser.add_argument("--methods", nargs="+", default=["AdaptFormer", "SSF"], choices=["AdaptFormer", "SSF"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--bottleneck-dim", type=int, default=64)

    # Frequency / sensitivity settings
    parser.add_argument("--lfer-low-ratio", type=float, default=0.25,
                        help="Rectangular rFFT low-frequency ratio used for LFER. Historical default: 0.25")
    parser.add_argument("--freq-eps", type=float, default=1e-6)
    parser.add_argument("--sweep", type=str, default="alpha", choices=["alpha", "lambda"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--alpha-values", type=str, default="0.125,0.25,0.375,0.5,0.625,0.75,0.875")
    parser.add_argument("--lambda-freq", type=float, default=0.5)
    parser.add_argument("--lambda-values", type=str, default="0,0.1,0.5,1,2")
    parser.add_argument("--num-heads", type=int, default=8)

    # ImageNet-C / efficiency
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 means all validation samples. Use e.g. 500 for a quick debug run.")
    parser.add_argument("--throughput-warmup", type=int, default=5)
    parser.add_argument("--throughput-batches", type=int, default=20)

    parser.add_argument("--results-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    project_root = find_project_root(args.project_root)
    if args.results_dir:
        results_root = Path(args.results_dir).expanduser().resolve()
    else:
        results_root = project_root / "imagenet-ex" / "results_aligned_supplement"
    for sub in ["checkpoints", "logs", "tables", "meta"]:
        ensure_dir(results_root / sub)
    meta = dict(vars(args))
    meta["project_root"] = str(project_root)
    write_json(results_root / "meta" / "run_args.json", meta)

    print(f"Project root: {project_root}")
    print(f"Results root: {results_root}")
    print(f"Stage: {args.stage}")

    if args.stage == "train_baselines":
        train_baselines(args.methods, project_root, results_root, args)
    elif args.stage == "eval_c":
        evaluate_imagenet_c(args.methods, project_root, results_root, args)
    elif args.stage == "efficiency":
        measure_efficiency(args.methods, project_root, results_root, args)
    elif args.stage == "sensitivity":
        run_sensitivity(project_root, results_root, args)
    elif args.stage == "collect":
        collect_main_table(results_root, args)
    elif args.stage == "all":
        train_baselines(args.methods, project_root, results_root, args)
        evaluate_imagenet_c(args.methods, project_root, results_root, args)
        measure_efficiency(args.methods, project_root, results_root, args)
        collect_main_table(results_root, args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
