"""Self-contained, GPU/RAM-cached, resumable & multi-worker Colab PRO 6000 / H100 trainer
for Phase 6: Synthetic Distance-Channel Gaussian Corruption Study.

Protocol parity (100% identical to Protocol 1 in main.tex):
  - Architectures: HybridRadioUNet (No-PE, 9,048,001 params) vs. HybridRadioUNet + Full 2D-PE (9,048,001 params)
  - Inputs: Unit-scaled Building B in {0,1} and Tx T in {0,1} UNTOUCHED; linear unit distance
    d_cor = sqrt((r-r_tx)^2 + (c-c_tx)^2) / 362.0 corrupted online with i.i.d. Gaussian noise
    N(0, sigma^2) and clamped to [0, 1].
  - Training: Pure pixelwise MSE, Adam (lr=1e-4, wd=0), FP32 (AMP off, matmul TF32 off),
    batch_size=15 (drop_last=True), 50 epochs, best validation RMSE checkpoint.
  - Seeds: {42, 123, 3407} (sigma=0.00 already exists from Phase 0 & Phase 5!).
  - Evaluation:
      * Validation & primary Test: matched-sigma Gaussian noise seeded deterministically per
        (split, sigma), ensuring identical noisy evaluation maps across both architectures & seeds.
      * Secondary Clean Test: sigma=0.00 clean distance diagnostic saved to test_clean_per_sample.csv.
  - Queues:
      * core3 (18 runs, ~6h on PRO 6000 --parallel 3): sigma in {0.05, 0.15, 0.30} x 2 archs x 3 seeds
      * all   (24 runs, ~8h on PRO 6000 --parallel 3): core3 + sigma=0.50 (5-point curve w/ sigma=0.00)
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
try:
    from skimage import io
except ImportError:
    from PIL import Image as _PILImage

    class _PilIoFallback:
        @staticmethod
        def imread(path):
            with _PILImage.open(path) as img:
                return np.asarray(img)

    io = _PilIoFallback()
from torch.utils.data import DataLoader, Dataset, RandomSampler
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, *args, **kwargs):
        return it


# ---------------------------------------------------------------------------
# Frozen protocol constants (exact match to Phases 0-5)
# ---------------------------------------------------------------------------
DB_RANGE = 80.0
IMAGE_SIZE = 256
DISTANCE_SCALE = 362.0
TARGET_THRESHOLD = 0.2
NUM_MAPS = 700
NUM_TX = 80
MAP_SHUFFLE_SEED = 42
SEEDS_3 = (42, 123, 3407)
EXPECTED_SPLIT_SHA256 = "8228c3cd5e8cdf964f2ff8829b063574bd6ebd04009f5f8f2969ff350cc9d6b8"


def get_legacy_splits() -> Dict[str, List[int]]:
    map_ids = np.arange(1, NUM_MAPS + 1, dtype=np.int16)
    rng = np.random.RandomState(MAP_SHUFFLE_SEED)
    rng.shuffle(map_ids)
    splits = {
        "train": [int(x) for x in map_ids[0:501]],
        "val": [int(x) for x in map_ids[501:601]],
        "test": [int(x) for x in map_ids[601:700]],
    }
    digest = hashlib.sha256(json.dumps(splits, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"Split SHA-256 mismatch: {digest} != {EXPECTED_SPLIT_SHA256}")
    return splits


# ---------------------------------------------------------------------------
# Exact HybridRadioUNet Architectures (bit-identical to Phases 0-5)
# ---------------------------------------------------------------------------
def conv_relu(in_ch: int, out_ch: int, kernel: int, padding: int, pool: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, padding=padding),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool, stride=pool),
    )


def conv_relu_transpose(in_ch: int, out_ch: int, kernel: int, padding: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=2, padding=padding),
        nn.ReLU(inplace=True),
    )


def build_2d_sincos_pos_embed(height: int = 16, width: int = 16, dim: int = 512) -> torch.Tensor:
    assert dim % 4 == 0
    d_quarter = dim // 4
    omega = torch.arange(d_quarter, dtype=torch.float32) / float(d_quarter)
    omega = 1.0 / (10000.0 ** omega)
    grid_y = torch.arange(height, dtype=torch.float32)
    grid_x = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    yy = yy.reshape(-1, 1)
    xx = xx.reshape(-1, 1)
    emb_y = torch.cat([torch.sin(yy * omega), torch.cos(yy * omega)], dim=1)
    emb_x = torch.cat([torch.sin(xx * omega), torch.cos(xx * omega)], dim=1)
    return torch.cat([emb_y, emb_x], dim=1).unsqueeze(0)


class TransformerBottleneck(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, pe_mode: str = "none") -> None:
        super().__init__()
        if pe_mode not in ("none", "qkv_mlp"):
            raise ValueError(f"Unknown pe_mode: {pe_mode}")
        self.pe_mode = pe_mode
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        if self.pe_mode != "none":
            self.register_buffer("pos_embed", build_2d_sincos_pos_embed(16, 16, dim), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        flat = x.flatten(2).transpose(1, 2)
        n1 = self.norm1(flat)
        if self.pe_mode == "qkv_mlp":
            n1_pe = n1 + self.pos_embed
            attended, _ = self.attention(n1_pe, n1_pe, n1_pe)
            flat = flat + attended
            flat = flat + self.mlp(self.norm2(flat) + self.pos_embed)
        else:
            attended, _ = self.attention(n1, n1, n1)
            flat = flat + attended
            flat = flat + self.mlp(self.norm2(flat))
        return flat.transpose(1, 2).reshape(batch, channels, height, width)


class HybridRadioUNet(nn.Module):
    def __init__(self, inputs: int = 3, pe_mode: str = "none") -> None:
        super().__init__()
        self.layer0 = conv_relu(inputs, 64, kernel=3, padding=1, pool=2)
        self.layer1 = conv_relu(64, 128, kernel=3, padding=1, pool=2)
        self.layer2 = conv_relu(128, 256, kernel=3, padding=1, pool=2)
        self.layer3 = conv_relu(256, 512, kernel=3, padding=1, pool=2)
        self.transformer = TransformerBottleneck(dim=512, num_heads=8, pe_mode=pe_mode)
        self.conv_up3 = conv_relu_transpose(512, 256, kernel=4, padding=1)
        self.dec3 = conv_relu(512, 256, kernel=3, padding=1, pool=1)
        self.conv_up2 = conv_relu_transpose(256, 128, kernel=4, padding=1)
        self.dec2 = conv_relu(256, 128, kernel=3, padding=1, pool=1)
        self.conv_up1 = conv_relu_transpose(128, 64, kernel=4, padding=1)
        self.dec1 = conv_relu(128, 64, kernel=3, padding=1, pool=1)
        self.conv_up0 = conv_relu_transpose(64, 32, kernel=4, padding=1)
        self.dec0 = conv_relu(32 + inputs, 32, kernel=3, padding=1, pool=1)
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.layer0(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        transformed = self.transformer(x3)
        u3 = self.dec3(torch.cat((self.conv_up3(transformed), x2), dim=1))
        u2 = self.dec2(torch.cat((self.conv_up2(u3), x1), dim=1))
        u1 = self.dec1(torch.cat((self.conv_up1(u2), x0), dim=1))
        u0 = self.dec0(torch.cat((self.conv_up0(u1), x), dim=1))
        return self.final_conv(u0)


def build_model_verified(arch: str) -> nn.Module:
    if arch == "hybrid":
        model = HybridRadioUNet(inputs=3, pe_mode="none")
    elif arch == "hybrid_2dpe":
        model = HybridRadioUNet(inputs=3, pe_mode="qkv_mlp")
    else:
        raise ValueError(f"Unknown arch: {arch}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (total, trainable) != (9048001, 9048001):
        raise RuntimeError(f"Param count mismatch for {arch}: {(total, trainable)}")
    return model


# ---------------------------------------------------------------------------
# Lossless RAM / GPU-Resident Cache (reuses /content/_p5_ssd_cache if present)
# ---------------------------------------------------------------------------
class RadioMapRAMCache:
    def __init__(
        self,
        data_root: Path,
        map_ids_to_load: Optional[Sequence[int]] = None,
        quiet: bool = False,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.b_dir = self.data_root / "png" / "buildings_complete"
        self.tx_dir = self.data_root / "png" / "antennas"
        self.g_dir = self.data_root / "gain" / "DPM"

        mids = sorted(set(int(m) for m in (map_ids_to_load if map_ids_to_load is not None else range(1, NUM_MAPS + 1))))
        self.mids = mids
        self.mid_to_slot = {m: i for i, m in enumerate(mids)}
        n = len(mids)

        self.gpu_buildings: Optional[torch.Tensor] = None
        self.gpu_tx_coords: Optional[torch.Tensor] = None
        self.gpu_gains: Optional[torch.Tensor] = None

        t0 = time.time()
        ssd_cache_dir = Path("/content/_p5_ssd_cache") if (n == NUM_MAPS and Path("/content").is_dir()) else None
        if ssd_cache_dir is not None and (ssd_cache_dir / "gains.npy").is_file() and (ssd_cache_dir / "buildings.npy").is_file():
            self.buildings = np.load(str(ssd_cache_dir / "buildings.npy"))
            self.tx_coords = np.load(str(ssd_cache_dir / "tx_coords.npy"))
            self.gains = np.load(str(ssd_cache_dir / "gains.npy"))
            if not quiet:
                print(f"[RAMCache] Fast-loaded {n} maps from SSD cache in {time.time() - t0:.1f}s.", flush=True)
        else:
            if not quiet:
                print(f"[RAMCache] Loading {n} maps ({n * NUM_TX:,} samples) into lossless uint8 RAM...", flush=True)
            self.buildings = np.zeros((n, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            self.tx_coords = np.zeros((n, NUM_TX, 2), dtype=np.int16)
            self.gains = np.zeros((n, NUM_TX, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            iterator = mids if quiet else tqdm(mids, desc="Caching RadioMapSeer DPM", leave=False)
            for slot, mid in enumerate(iterator):
                b = np.asarray(io.imread(str(self.b_dir / f"{mid}.png")), dtype=np.uint8)
                if b.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(f"Unexpected building shape {b.shape} for map {mid}")
                self.buildings[slot] = b
                for ti in range(NUM_TX):
                    tx = np.asarray(io.imread(str(self.tx_dir / f"{mid}_{ti}.png")), dtype=np.uint8)
                    nz = np.argwhere(tx > 0)
                    if len(nz) != 1 or int(tx[nz[0, 0], nz[0, 1]]) != 255:
                        raise ValueError(f"Unexpected Tx mask in {mid}_{ti}.png: count={len(nz)}")
                    self.tx_coords[slot, ti, 0] = int(nz[0, 0])
                    self.tx_coords[slot, ti, 1] = int(nz[0, 1])
                    self.gains[slot, ti] = np.asarray(io.imread(str(self.g_dir / f"{mid}_{ti}.png")), dtype=np.uint8)
            if ssd_cache_dir is not None:
                ssd_cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(str(ssd_cache_dir / "buildings.npy"), self.buildings)
                np.save(str(ssd_cache_dir / "tx_coords.npy"), self.tx_coords)
                np.save(str(ssd_cache_dir / "gains.npy"), self.gains)
            if not quiet:
                ram_gb = (self.buildings.nbytes + self.tx_coords.nbytes + self.gains.nbytes) / (1024 ** 3)
                print(f"[RAMCache] Ready in {time.time() - t0:.1f}s ({ram_gb:.2f} GB RAM).", flush=True)

    def move_to_gpu(self, device: torch.device, quiet: bool = False) -> None:
        if device.type != "cuda" or self.gpu_gains is not None:
            return
        t0 = time.time()
        self.gpu_buildings = torch.from_numpy(self.buildings).to(device)
        self.gpu_tx_coords = torch.from_numpy(self.tx_coords).to(device)
        self.gpu_gains = torch.from_numpy(self.gains).to(device)
        vram_gb = (self.gpu_buildings.nbytes + self.gpu_tx_coords.nbytes + self.gpu_gains.nbytes) / (1024 ** 3)
        if not quiet:
            print(f"[GPUCache] Dataset resident in VRAM ({vram_gb:.2f} GB) in {time.time() - t0:.1f}s.", flush=True)

    def verify_pixel_exactness(self, quiet: bool = False) -> None:
        ys, xs = np.meshgrid(np.arange(IMAGE_SIZE, dtype=np.float64), np.arange(IMAGE_SIZE, dtype=np.float64), indexing="ij")
        for mid in self.mids[:8]:
            slot = self.mid_to_slot[mid]
            for ti in (0, 39):
                b_disk = np.asarray(io.imread(str(self.b_dir / f"{mid}.png")), dtype=np.float32)
                tx_disk = np.asarray(io.imread(str(self.tx_dir / f"{mid}_{ti}.png")), dtype=np.float32)
                g_disk = np.asarray(io.imread(str(self.g_dir / f"{mid}_{ti}.png")), dtype=np.float32)
                r, c = int(self.tx_coords[slot, ti, 0]), int(self.tx_coords[slot, ti, 1])
                tx_rec = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
                tx_rec[r, c] = 255.0
                edt_disk = (distance_transform_edt(tx_disk == 0) / DISTANCE_SCALE).astype(np.float32)
                edt_ana = (np.sqrt((ys - r) ** 2 + (xs - c) ** 2) / DISTANCE_SCALE).astype(np.float32)
                assert float(np.max(np.abs(b_disk - self.buildings[slot].astype(np.float32)))) == 0.0
                assert float(np.max(np.abs(tx_disk - tx_rec))) == 0.0
                assert float(np.max(np.abs(g_disk - self.gains[slot, ti].astype(np.float32)))) == 0.0
                assert float(np.max(np.abs(edt_disk - edt_ana))) == 0.0
        if not quiet:
            print("[RAMCache] Pixel-exactness verified: max |RAM - Disk/SciPy EDT| == 0.000000.", flush=True)


class CachedRadioMapDataset(Dataset):
    def __init__(self, cache: RadioMapRAMCache, map_ids: Sequence[int]) -> None:
        self.cache = cache
        self.map_ids = [int(m) for m in map_ids]
        self.slots = np.array([cache.mid_to_slot[m] for m in self.map_ids], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.map_ids) * NUM_TX

    def __getitem__(self, index: int):
        map_off, tx_i = divmod(int(index), NUM_TX)
        slot = int(self.slots[map_off])
        return (
            torch.from_numpy(self.cache.buildings[slot]),
            torch.from_numpy(self.cache.tx_coords[slot, tx_i]),
            torch.from_numpy(self.cache.gains[slot, tx_i]),
            int(index),
            int(self.map_ids[map_off]),
            int(tx_i),
        )


def assemble_noisy_distance_batch(
    b_u8: torch.Tensor,
    tx_rc: torch.Tensor,
    g_u8: torch.Tensor,
    noise_sigma: float,
    noise_gen: Optional[torch.Generator],
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble unit-scaled [B, T, clamp(d_cor + N(0, sigma^2), 0, 1)] directly on device.

    Building mask B in {0, 1} and Tx mask T in {0, 1} remain strictly noiseless.
    """
    B = b_u8.shape[0]
    b_f = (b_u8.to(device, non_blocking=True).float() if b_u8.device != device else b_u8.float()) / 255.0
    rc = tx_rc.to(device, non_blocking=True).long() if tx_rc.device != device else tx_rc.long()
    g_f = g_u8.to(device, non_blocking=True).float() if g_u8.device != device else g_u8.float()

    tx_f = torch.zeros((B, IMAGE_SIZE, IMAGE_SIZE), device=device, dtype=torch.float32)
    tx_f[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 1.0

    r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
    c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
    d_f = (torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE).float()

    if noise_sigma > 0.0:
        eps = torch.empty_like(d_f).normal_(mean=0.0, std=float(noise_sigma), generator=noise_gen)
        d_f = torch.clamp(d_f + eps, 0.0, 1.0)

    x_in = torch.stack((b_f, tx_f, d_f), dim=1)

    target = g_f / 255.0
    target = torch.clamp(target, min=TARGET_THRESHOLD)
    target = ((target - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)).unsqueeze(1)
    return x_in, target


def iter_gpu_batches(
    cache: RadioMapRAMCache,
    map_ids: Sequence[int],
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
):
    n_maps = len(map_ids)
    total = n_maps * NUM_TX
    slots_t = torch.tensor([cache.mid_to_slot[m] for m in map_ids], device=device, dtype=torch.long)
    map_ids_arr = np.asarray(map_ids, dtype=np.int32)

    if shuffle:
        perm_cpu = torch.tensor(list(RandomSampler(range(total), generator=generator)), dtype=torch.long)
    else:
        perm_cpu = torch.arange(total, dtype=torch.long)
    n_usable = (total // batch_size) * batch_size if drop_last else total
    perm_gpu = perm_cpu[:n_usable].to(device, non_blocking=True)

    for start in range(0, n_usable, batch_size):
        end = min(start + batch_size, n_usable)
        idx_g = perm_gpu[start:end]
        map_off = torch.div(idx_g, NUM_TX, rounding_mode="floor")
        tx_i = idx_g - map_off * NUM_TX
        slot_idx = slots_t[map_off]

        idx_np = perm_cpu[start:end].numpy()
        mo_np = idx_np // NUM_TX
        ti_np = idx_np % NUM_TX
        yield (
            cache.gpu_buildings[slot_idx],
            cache.gpu_tx_coords[slot_idx, tx_i],
            cache.gpu_gains[slot_idx, tx_i],
            idx_np,
            map_ids_arr[mo_np],
            ti_np,
        )


# ---------------------------------------------------------------------------
# Reproducibility, IO helpers, and Phase 6 Queue
# ---------------------------------------------------------------------------
def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    del worker_id
    ws = torch.initial_seed() % (2 ** 32)
    np.random.seed(ws)
    random.seed(ws)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def sigma_tag(sigma: float) -> str:
    return f"sigma_{sigma:.2f}".replace(".", "p")


@dataclass(frozen=True)
class RunSpec:
    arch: str
    noise_sigma: float
    seed: int
    rel_dir: str
    epochs: int = 50


def build_queue(queue_name: str) -> List[RunSpec]:
    def _make(sigmas: Sequence[float]) -> List[RunSpec]:
        out: List[RunSpec] = []
        for sg in sigmas:
            st = sigma_tag(sg)
            for arch in ("hybrid", "hybrid_2dpe"):
                for s in SEEDS_3:
                    out.append(RunSpec(arch=arch, noise_sigma=float(sg), seed=s, rel_dir=f"{st}/{arch}__unit_correct_{st}/seed_{s}"))
        return out

    mapping = {
        "sigma_0p05": _make([0.05]),
        "sigma_0p15": _make([0.15]),
        "sigma_0p30": _make([0.30]),
        "sigma_0p50": _make([0.50]),
        "core3": _make([0.05, 0.15, 0.30]),
        "all": _make([0.05, 0.15, 0.30, 0.50]),
    }
    if queue_name not in mapping:
        raise ValueError(f"Unknown queue '{queue_name}'. Choose from {list(mapping)}")
    return mapping[queue_name]


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    cache: RadioMapRAMCache,
    map_ids: Sequence[int],
    eval_sigma: float,
    eval_seed_offset: int,
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    device: torch.device,
    eval_bs: int = 64,
    workers: int = 0,
    collect_per_sample: bool = False,
    max_batches: int = 0,
) -> Tuple[dict, List[dict]]:
    """Deterministic evaluation under fixed per-split, per-sigma Gaussian noise (or clean when sigma=0)."""
    model.eval()
    sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    abs_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    csq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    total_pixels = 0
    total_samples = 0
    rows: List[dict] = []

    noise_gen = None
    if eval_sigma > 0.0:
        noise_gen = torch.Generator(device=device)
        noise_gen.manual_seed(eval_seed_offset + int(round(eval_sigma * 10000)))

    if cache.gpu_gains is not None:
        batch_iter = iter_gpu_batches(cache, map_ids, eval_bs, shuffle=False, drop_last=False, device=device)
    else:
        ds = CachedRadioMapDataset(cache, map_ids)
        batch_iter = DataLoader(ds, batch_size=eval_bs, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"))

    for b_idx, (b_u8, tx_rc, g_u8, s_idx, map_id, tx_i) in enumerate(batch_iter):
        if max_batches and b_idx >= max_batches:
            break
        x_in, target = assemble_noisy_distance_batch(b_u8, tx_rc, g_u8, eval_sigma, noise_gen, ys_t, xs_t, device)
        pred = model(x_in).float()
        diff = pred - target
        sq = diff.square()
        ab = diff.abs()
        csq = (pred.clamp(0.0, 1.0) - target).square()

        bs = int(target.shape[0])
        sq_sum_t += sq.sum(dtype=torch.float64)
        abs_sum_t += ab.sum(dtype=torch.float64)
        csq_sum_t += csq.sum(dtype=torch.float64)
        total_pixels += int(target.numel())
        total_samples += bs

        if collect_per_sample:
            per_rmse = torch.sqrt(sq.mean(dim=(1, 2, 3))).cpu().numpy() * DB_RANGE
            per_mae = ab.mean(dim=(1, 2, 3)).cpu().numpy() * DB_RANGE
            per_crmse = torch.sqrt(csq.mean(dim=(1, 2, 3))).cpu().numpy() * DB_RANGE
            for k in range(len(per_rmse)):
                rows.append({
                    "sample_index": int(s_idx[k]),
                    "map_id": int(map_id[k]),
                    "tx_index": int(tx_i[k]),
                    "rmse_db_raw": float(per_rmse[k]),
                    "mae_db_raw": float(per_mae[k]),
                    "rmse_db_clamped": float(per_crmse[k]),
                })

    sq_sum = float(sq_sum_t.item())
    abs_sum = float(abs_sum_t.item())
    clamped_sq_sum = float(csq_sum_t.item())
    summary = {
        "eval_sigma": float(eval_sigma),
        "samples": total_samples,
        "pixels": total_pixels,
        "mse_normalized": sq_sum / max(total_pixels, 1),
        "rmse_db": math.sqrt(sq_sum / max(total_pixels, 1)) * DB_RANGE,
        "mae_db": (abs_sum / max(total_pixels, 1)) * DB_RANGE,
        "rmse_db_clamped": math.sqrt(clamped_sq_sum / max(total_pixels, 1)) * DB_RANGE,
    }
    return summary, rows


def is_run_complete(run_dir: Path, expected_epochs: int) -> bool:
    req = ("manifest.json", "metrics.json", "history.csv", "test_per_sample.csv", "test_clean_per_sample.csv", "best.pt")
    if any(not (run_dir / f).is_file() for f in req):
        return False
    try:
        m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if m.get("status") != "complete" or m["test"]["samples"] != 7920:
            return False
        with (run_dir / "history.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return len(rows) == expected_epochs
    except Exception:
        return False


def _write_per_sample_csv(path: Path, rows: List[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_index", "map_id", "tx_index", "rmse_db_raw", "mae_db_raw", "rmse_db_clamped"]
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(tmp), str(path))


def run_single_experiment(
    spec: RunSpec,
    cache: RadioMapRAMCache,
    splits: Dict[str, List[int]],
    output_root: Path,
    device: torch.device,
    workers: int = 0,
    eval_bs: int = 64,
    smoke: bool = False,
    keep_last: bool = False,
    log_prefix: str = "",
) -> None:
    epochs = spec.epochs
    run_dir = output_root / spec.rel_dir
    if not smoke and is_run_complete(run_dir, epochs):
        m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        print(
            f"{log_prefix}[SKIP COMPLETE] {spec.rel_dir} | best_ep={m['best_epoch']} "
            f"val={m['val']['rmse_db']:.4f} test_noisy={m['test']['rmse_db']:.4f} test_clean={m['test_clean']['rmse_db']:.4f} dB",
            flush=True,
        )
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    set_reproducibility(spec.seed)
    model = build_model_verified(spec.arch).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=1e-4, weight_decay=0.0)

    ys_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, IMAGE_SIZE, 1)
    xs_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, 1, IMAGE_SIZE)

    if smoke:
        gen = torch.Generator().manual_seed(spec.seed)
        tr_noise_gen = torch.Generator(device=device).manual_seed(spec.seed * 100000 + 138)
        if cache.gpu_gains is not None:
            tr_iter = iter_gpu_batches(cache, splits["train"], 15, shuffle=True, drop_last=True, device=device, generator=gen)
        else:
            tr_ds = CachedRadioMapDataset(cache, splits["train"])
            tr_iter = DataLoader(tr_ds, batch_size=15, shuffle=True, drop_last=True, num_workers=0, generator=gen)
        model.train()
        t0 = time.time()
        for step, (b_u8, tx_rc, g_u8, _, _, _) in enumerate(tr_iter):
            if step >= 4:
                break
            x_in, target = assemble_noisy_distance_batch(b_u8, tx_rc, g_u8, spec.noise_sigma, tr_noise_gen, ys_t, xs_t, device)
            # Contract checks: B and T strictly binary {0,1}; noisy D strictly clamped to [0,1]
            assert torch.all((x_in[:, 0] == 0.0) | (x_in[:, 0] == 1.0)), "Building mask corrupted!"
            assert torch.all((x_in[:, 1] == 0.0) | (x_in[:, 1] == 1.0)), "Tx mask corrupted!"
            assert float(x_in[:, 2].min().item()) >= 0.0 and float(x_in[:, 2].max().item()) <= 1.0, "Distance out of [0,1]!"
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_in)
            loss = F.mse_loss(pred, target)
            loss.backward()
            gnorm = float(torch.sqrt(sum(p.grad.float().square().sum() for p in trainable if p.grad is not None)).item())
            assert math.isfinite(float(loss.item())) and gnorm > 0.0
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        val_m1, _ = evaluate_split(model, cache, splits["val"], spec.noise_sigma, 700000, ys_t, xs_t, device, eval_bs=16, max_batches=2)
        val_m2, _ = evaluate_split(model, cache, splits["val"], spec.noise_sigma, 700000, ys_t, xs_t, device, eval_bs=16, max_batches=2)
        assert abs(val_m1["rmse_db"] - val_m2["rmse_db"]) < 1e-7, "Eval noise not deterministic!"
        clean_m, _ = evaluate_split(model, cache, splits["val"], 0.0, 800000, ys_t, xs_t, device, eval_bs=16, max_batches=2)
        print(
            f"{log_prefix}[SMOKE PASS] {spec.rel_dir} (sigma={spec.noise_sigma:.2f}, gpu_cache={cache.gpu_gains is not None}) | "
            f"4 steps in {dt:.2f}s | mse={loss.item():.5f} gnorm={gnorm:.4f} val_noisy={val_m1['rmse_db']:.3f} val_clean={clean_m['rmse_db']:.3f} dB",
            flush=True,
        )
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return

    manifest = {
        "schema": "access-phase6-noise-v1",
        "run_spec": {
            "arch": spec.arch,
            "preprocess": "unit_correct_gaussian_noise",
            "noise_sigma": spec.noise_sigma,
            "noise_clamp": [0.0, 1.0],
            "noise_target_channel": 2,
            "channels": 3,
            "seed": spec.seed,
            "protocol": "P1",
            "rel_dir": spec.rel_dir,
        },
        "training": {
            "epochs": epochs,
            "optimizer": "Adam",
            "lr": 1e-4,
            "weight_decay": 0.0,
            "scheduler": "fixed",
            "batch_size": 15,
            "eval_batch_size": eval_bs,
            "drop_last": True,
            "amp": False,
            "gpu_cache": cache.gpu_gains is not None,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic": True,
            "split_mode": "legacy",
            "split_sha256": EXPECTED_SPLIT_SHA256,
        },
        "parameters": {"total": 9048001, "trainable": 9048001},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    }
    atomic_write_json(run_dir / "manifest.json", manifest)

    start_epoch = 1
    best_val_rmse = float("inf")
    best_epoch = 0
    history_rows: List[dict] = []
    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    history_path = run_dir / "history.csv"
    log_path = run_dir / "run.log"

    if last_ckpt_path.is_file() and history_path.is_file():
        ckpt = torch.load(str(last_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_rmse = float(ckpt["best_val_rmse"])
        best_epoch = int(ckpt["best_epoch"])
        with history_path.open(encoding="utf-8", newline="") as f:
            history_rows = [row for row in csv.DictReader(f) if int(row["epoch"]) < start_epoch]
        print(f"{log_prefix}[RESUME] {spec.rel_dir} from epoch {start_epoch}/{epochs} (best={best_val_rmse:.4f}@{best_epoch})", flush=True)
    else:
        print(f"{log_prefix}[START]  {spec.rel_dir} (arch={spec.arch}, sigma={spec.noise_sigma:.2f}, seed={spec.seed})", flush=True)

    t_start_run = time.time()
    history_fields = [
        "epoch", "lr", "train_mse", "train_samples",
        "val_rmse_db", "val_mae_db", "val_mse_normalized", "epoch_seconds",
    ]
    train_ds = None if cache.gpu_gains is not None else CachedRadioMapDataset(cache, splits["train"])

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator().manual_seed(spec.seed * 1000 + epoch)
        tr_noise_gen = torch.Generator(device=device).manual_seed(spec.seed * 100000 + epoch * 131 + 7)
        if cache.gpu_gains is not None:
            tr_iter = iter_gpu_batches(cache, splits["train"], 15, shuffle=True, drop_last=True, device=device, generator=gen)
        else:
            tr_iter = DataLoader(
                train_ds, batch_size=15, shuffle=True, drop_last=True,
                num_workers=workers, pin_memory=(device.type == "cuda"),
                worker_init_fn=seed_worker, generator=gen,
            )

        model.train()
        tr_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_samples = 0
        for b_u8, tx_rc, g_u8, _, _, _ in tr_iter:
            x_in, target = assemble_noisy_distance_batch(b_u8, tx_rc, g_u8, spec.noise_sigma, tr_noise_gen, ys_t, xs_t, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_in)
            mse = F.mse_loss(pred, target)
            mse.backward()
            optimizer.step()

            bs = int(target.shape[0])
            tr_sq_sum_t += mse.detach().double() * bs
            tr_samples += bs

        train_mse = float(tr_sq_sum_t.item()) / max(tr_samples, 1)
        val_m, _ = evaluate_split(
            model, cache, splits["val"], spec.noise_sigma, 700000, ys_t, xs_t, device, eval_bs=eval_bs, workers=workers
        )
        ep_sec = time.time() - t_ep

        if val_m["rmse_db"] < best_val_rmse:
            best_val_rmse = val_m["rmse_db"]
            best_epoch = epoch
            atomic_torch_save(best_ckpt_path, {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_rmse": best_val_rmse,
                "model_state": model.state_dict(),
                "run_spec": manifest["run_spec"],
            })

        atomic_torch_save(last_ckpt_path, {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_rmse": best_val_rmse,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "run_spec": manifest["run_spec"],
        })

        history_rows.append({
            "epoch": epoch,
            "lr": current_lr,
            "train_mse": train_mse,
            "train_samples": tr_samples,
            "val_rmse_db": val_m["rmse_db"],
            "val_mae_db": val_m["mae_db"],
            "val_mse_normalized": val_m["mse_normalized"],
            "epoch_seconds": round(ep_sec, 2),
        })
        tmp_hist = history_path.with_suffix(".csv.tmp")
        with tmp_hist.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_fields)
            writer.writeheader()
            writer.writerows(history_rows)
        os.replace(str(tmp_hist), str(history_path))

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        msg = (
            f"[{ts}] {spec.rel_dir} ep={epoch:02d}/{epochs} train_mse={train_mse:.6f} "
            f"val_rmse={val_m['rmse_db']:.4f} best={best_val_rmse:.4f}@{best_epoch} ({ep_sec:.1f}s)"
        )
        print(f"{log_prefix}{msg}", flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    best_ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)

    val_best_m, _ = evaluate_split(
        model, cache, splits["val"], spec.noise_sigma, 700000, ys_t, xs_t, device, eval_bs=eval_bs, workers=workers
    )
    test_best_m, test_rows = evaluate_split(
        model, cache, splits["test"], spec.noise_sigma, 800000, ys_t, xs_t, device,
        eval_bs=eval_bs, workers=workers, collect_per_sample=True
    )
    test_clean_m, test_clean_rows = evaluate_split(
        model, cache, splits["test"], 0.0, 900000, ys_t, xs_t, device,
        eval_bs=eval_bs, workers=workers, collect_per_sample=True
    )

    _write_per_sample_csv(run_dir / "test_per_sample.csv", test_rows)
    _write_per_sample_csv(run_dir / "test_clean_per_sample.csv", test_clean_rows)

    metrics_payload = {
        "status": "complete",
        "run_spec": manifest["run_spec"],
        "best_epoch": best_epoch,
        "val": val_best_m,
        "test": test_best_m,
        "test_clean": test_clean_m,
        "elapsed_seconds_this_invocation": time.time() - t_start_run,
    }
    atomic_write_json(run_dir / "metrics.json", metrics_payload)

    if not keep_last and last_ckpt_path.is_file():
        last_ckpt_path.unlink()

    done_msg = (
        f"[COMPLETE] {spec.rel_dir} | best_ep={best_epoch} "
        f"val={val_best_m['rmse_db']:.4f} test_noisy={test_best_m['rmse_db']:.4f} "
        f"test_clean={test_clean_m['rmse_db']:.4f} dB"
    )
    print(f"{log_prefix}{done_msg}", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(done_msg + "\n")

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def aggregate_completed(output_root: Path) -> None:
    all_specs = build_queue("all")
    rows = []
    for sp in all_specs:
        mp = output_root / sp.rel_dir / "metrics.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("status") != "complete":
            continue
        rows.append({
            "arch": sp.arch,
            "noise_sigma": sp.noise_sigma,
            "seed": sp.seed,
            "best_epoch": m["best_epoch"],
            "val_rmse_db": m["val"]["rmse_db"],
            "test_rmse_db": m["test"]["rmse_db"],
            "test_mae_db": m["test"]["mae_db"],
            "test_clean_rmse_db": m["test_clean"]["rmse_db"],
            "test_clean_mae_db": m["test_clean"]["mae_db"],
        })
    if not rows:
        return
    sum_dir = output_root / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)
    tmp_r = sum_dir / "phase6_runs.csv.tmp"
    with tmp_r.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(str(tmp_r), str(sum_dir / "phase6_runs.csv"))

    grouped: Dict[Tuple, List[dict]] = {}
    for r in rows:
        grouped.setdefault((r["noise_sigma"], r["arch"]), []).append(r)
    sum_rows = []
    for (sg, arch), items in sorted(grouped.items()):
        rmses = [x["test_rmse_db"] for x in items]
        maes = [x["test_mae_db"] for x in items]
        crmses = [x["test_clean_rmse_db"] for x in items]
        vals = [x["val_rmse_db"] for x in items]
        n = len(items)
        sum_rows.append({
            "noise_sigma": sg,
            "arch": arch,
            "n": n,
            "val_rmse_mean": float(np.mean(vals)),
            "val_rmse_std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
            "test_rmse_mean": float(np.mean(rmses)),
            "test_rmse_std": float(np.std(rmses, ddof=1)) if n > 1 else 0.0,
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_std": float(np.std(maes, ddof=1)) if n > 1 else 0.0,
            "test_clean_rmse_mean": float(np.mean(crmses)),
            "test_clean_rmse_std": float(np.std(crmses, ddof=1)) if n > 1 else 0.0,
        })
    tmp_s = sum_dir / "phase6_summary.csv.tmp"
    with tmp_s.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    os.replace(str(tmp_s), str(sum_dir / "phase6_summary.csv"))
    print(f"[SUMMARY] Updated {sum_dir / 'phase6_summary.csv'} ({len(rows)}/{len(all_specs)} runs complete).", flush=True)


def launch_parallel_workers(args: argparse.Namespace, queue: List[RunSpec]) -> None:
    pending = [sp for sp in queue if not is_run_complete(args.output_root / sp.rel_dir, sp.epochs)]
    if not pending:
        print("[PARALLEL] All runs in queue are already complete!", flush=True)
        aggregate_completed(args.output_root)
        return

    k = min(int(args.parallel), len(pending))
    print(f"[PARALLEL] Launching {k} concurrent workers on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} for {len(pending)} pending runs...", flush=True)

    warm_cache = RadioMapRAMCache(args.data_root)
    warm_cache.verify_pixel_exactness()
    del warm_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    buckets: List[List[str]] = [[] for _ in range(k)]
    for i, sp in enumerate(pending):
        buckets[i % k].append(sp.rel_dir)

    procs: List[Tuple[int, subprocess.Popen]] = []
    threads: List[threading.Thread] = []
    summary_lock = threading.Lock()

    def _stream(wid: int, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip("\r\n")
            print(f"[W{wid}] {text}", flush=True)
            if "[COMPLETE]" in text:
                with summary_lock:
                    aggregate_completed(args.output_root)

    for wid, rel_list in enumerate(buckets):
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--data-root", str(args.data_root),
            "--output-root", str(args.output_root),
            "--queue", args.queue,
            "--workers", str(args.workers),
            "--eval-bs", str(args.eval_bs),
            "--parallel", "1",
            "--no-summary",
            "--worker-tag", f"W{wid}",
            "--only-rel-dirs", ",".join(rel_list),
        ]
        if args.gpu_cache:
            cmd.append("--gpu-cache")
        if args.no_gpu_cache:
            cmd.append("--no-gpu-cache")
        if args.keep_last:
            cmd.append("--keep-last")
        print(f"[PARALLEL] Worker W{wid} assigned {len(rel_list)} runs: {rel_list}", flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs.append((wid, p))
        t = threading.Thread(target=_stream, args=(wid, p), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(2.0)

    rc_any = 0
    for wid, p in procs:
        rc = p.wait()
        if rc != 0:
            print(f"[PARALLEL ERROR] Worker W{wid} exited with code {rc}!", flush=True)
            rc_any = rc
    for t in threads:
        t.join(timeout=5.0)
    aggregate_completed(args.output_root)
    if rc_any != 0:
        raise SystemExit(rc_any)
    print("[PARALLEL ALL COMPLETE] Every worker finished cleanly!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Gaussian-Noise Robustness Trainer (Protocol 1).")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--queue",
        choices=("all", "core3", "sigma_0p05", "sigma_0p15", "sigma_0p30", "sigma_0p50"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpu-cache", action="store_true")
    parser.add_argument("--no-gpu-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--keep-last", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--worker-tag", type=str, default="")
    parser.add_argument("--only-rel-dirs", type=str, default="")
    args = parser.parse_args()

    queue = build_queue(args.queue)
    if args.only_rel_dirs:
        allow = set(x.strip() for x in args.only_rel_dirs.split(",") if x.strip())
        queue = [sp for sp in queue if sp.rel_dir in allow]

    if args.status:
        done = 0
        for sp in queue:
            ok = is_run_complete(args.output_root / sp.rel_dir, sp.epochs)
            done += int(ok)
            mark = "DONE" if ok else "TODO"
            extra = ""
            if ok:
                m = json.loads((args.output_root / sp.rel_dir / "metrics.json").read_text(encoding="utf-8"))
                extra = f" | noisy={m['test']['rmse_db']:.4f} clean={m['test_clean']['rmse_db']:.4f} dB (ep={m['best_epoch']})"
            print(f"  [{mark}] {sp.rel_dir}{extra}")
        print(f"Total: {done}/{len(queue)} complete.")
        aggregate_completed(args.output_root)
        return

    if args.parallel > 1 and not args.smoke:
        launch_parallel_workers(args, queue)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_gpu_cache = False
    if device.type == "cuda" and not args.no_gpu_cache:
        use_gpu_cache = args.gpu_cache or (vram_gb >= 24.0)

    quiet_cache = bool(args.worker_tag)
    if not quiet_cache:
        print(f"[ENV] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}, {vram_gb:.1f} GB) | PyTorch={torch.__version__} | gpu_cache={use_gpu_cache}", flush=True)
    splits = get_legacy_splits()

    if args.smoke:
        smoke_splits = {"train": splits["train"][:10], "val": splits["val"][:5], "test": splits["test"][:5]}
        load_mids = smoke_splits["train"] + smoke_splits["val"] + smoke_splits["test"]
        cache = RadioMapRAMCache(args.data_root, map_ids_to_load=load_mids)
        cache.verify_pixel_exactness()
        if args.gpu_cache and device.type == "cuda":
            cache.move_to_gpu(device)
        seen = set()
        for sp in queue:
            key = (sp.arch, sp.noise_sigma)
            if key in seen:
                continue
            seen.add(key)
            run_single_experiment(sp, cache, smoke_splits, args.output_root, device, workers=0, eval_bs=16, smoke=True)
        print(f"[SMOKE ALL PASSED] Verified {len(seen)} distinct (arch, sigma) configs cleanly!", flush=True)
        return

    cache = RadioMapRAMCache(args.data_root, quiet=quiet_cache)
    if not quiet_cache:
        cache.verify_pixel_exactness()
    if use_gpu_cache:
        cache.move_to_gpu(device, quiet=quiet_cache)

    for sp in queue:
        run_single_experiment(
            sp, cache, splits, args.output_root, device,
            workers=args.workers, eval_bs=args.eval_bs, smoke=False, keep_last=args.keep_last
        )
        if not args.no_summary:
            aggregate_completed(args.output_root)


if __name__ == "__main__":
    main()
