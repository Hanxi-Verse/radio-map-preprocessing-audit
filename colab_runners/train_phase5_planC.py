"""Self-contained, GPU/RAM-cached, resumable & multi-worker Colab PRO 6000 trainer for Phase 5 (40 controlled runs).

v2 Fast Engine (100% bit-exact protocol & full resume compatibility with v1 checkpoints):
  - Optional --gpu-cache (auto-enabled on >=24 GB VRAM GPUs): keeps the lossless 3.64 GB uint8 dataset
    directly in GPU VRAM, eliminating 40,080 Python __getitem__ calls, 2,672 H2D transfers, and 2,672
    per-step .item() CUDA sync stalls per epoch while matching DataLoader RandomSampler permutations.
  - Eval batch size 64 (mathematically identical to 16 since no BatchNorm exists in any audited model).
  - Single-GPU --parallel K (recommended K=3 on 96 GB RTX PRO 6000): precomputes shared LOS cache once
    (if needed), partitions incomplete runs into K strictly disjoint worker queues, and runs K training
    processes concurrently on the same GPU (~20 GB / 96 GB VRAM), cutting wall-clock time & Colab CUs ~2.5-3x!

Phase 5 controlled experiment matrix (40 controlled runs):
  1) m1_pe_grid       (6 runs, P1 50ep): HybridRadioUNet-2DPE + {unit_correct, unit_buggy} x 3 seeds
  2) m2_radiounet_3ch (6 runs, P1 50ep): Upstream RadioWNet firstU (3ch) + {unit_correct, unit_buggy} x 3 seeds
  3) m3_pe_mechanism  (6 runs, P1 50ep): HybridRadioUNet-2DPE-QKOnly (DETR Q/K-only) + CoordConv (4ch) x 3 seeds
  4) m4_scale_interv  (3 runs, P1 50ep): HybridRadioUNet + byte_balanced_correct (B, T, D*255 in [0,255]) x 3 seeds
  5) m7_los_prior     (4 runs, P2 80ep, AdamW+AMP): LOS-gated radial prior (lam=0.3) x 3 + 1 uncond calib (seed 42)
  6) m9_log_dist      (3 runs, P1 50ep): HybridRadioUNet + unit_logdist (ln(1+d)/ln(1+362), FSPL-aligned) x 3 seeds
  7) m5_seeds_5      (12 runs, P1 50ep): Seeds {7, 2024} on 6 core Hybrid cells -> expands all to n=5 seeds
"""

from __future__ import annotations

import argparse
import ast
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
# Frozen protocol constants & cryptographic verification contracts
# ---------------------------------------------------------------------------
DB_RANGE = 80.0
IMAGE_SIZE = 256
DISTANCE_SCALE = 362.0
LOG_DISTANCE_DENOM = math.log1p(DISTANCE_SCALE)
TARGET_THRESHOLD = 0.2
NUM_MAPS = 700
NUM_TX = 80
MAP_SHUFFLE_SEED = 42
SEEDS_3 = (42, 123, 3407)
SEEDS_EXTRA_2 = (7, 2024)

EXPECTED_SPLIT_SHA256 = "8228c3cd5e8cdf964f2ff8829b063574bd6ebd04009f5f8f2969ff350cc9d6b8"
EXPECTED_UPSTREAM_AST_SHA256 = "18fc94e0a37b16c2931b3ee172ecfc77d02e85df2cad3ede4d7ae018a84dc752"
EXPECTED_UPSTREAM_SRC_SHA256 = "caf4eb93d57e397f2faf28c01417817dc6122379340d78c395fd18255229e990"
UPSTREAM_COMMIT = "36ab70663443af615c37051ce97da14d04925c7a"


UPSTREAM_RADIOWNET_SOURCE = '''
def convrelu(in_channels, out_channels, kernel, padding, pool):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool, stride=pool, padding=0, dilation=1, return_indices=False, ceil_mode=False)
    )

def convreluT(in_channels, out_channels, kernel, padding):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel, stride=2, padding=padding),
        nn.ReLU(inplace=True)
    )

class RadioWNet(nn.Module):
    def __init__(self,inputs=2,phase="firstU"):
        super().__init__()
        self.inputs=inputs
        self.phase=phase
        if inputs<=3:
            self.layer00 = convrelu(inputs, 6, 3, 1,1)
            self.layer0 = convrelu(6, 40, 5, 2,2)
        else:
            self.layer00 = convrelu(inputs, 10, 3, 1,1)
            self.layer0 = convrelu(10, 40, 5, 2,2)
        self.layer1 = convrelu(40, 50, 5, 2,2)
        self.layer10 = convrelu(50, 60, 5, 2,1)
        self.layer2 = convrelu(60, 100, 5, 2,2)
        self.layer20 = convrelu(100, 100, 3, 1,1)
        self.layer3 = convrelu(100, 150, 5, 2,2)
        self.layer4 =convrelu(150, 300, 5, 2,2)
        self.layer5 =convrelu(300, 500, 5, 2,2)
        self.conv_up5 =convreluT(500, 300, 4, 1)
        self.conv_up4 = convreluT(300+300, 150, 4, 1)
        self.conv_up3 = convreluT(150 + 150, 100, 4, 1)
        self.conv_up20 = convrelu(100 + 100, 100, 3, 1, 1)
        self.conv_up2 = convreluT(100 + 100, 60, 6, 2)
        self.conv_up10 = convrelu(60 + 60, 50, 5, 2, 1)
        self.conv_up1 = convreluT(50 + 50, 40, 6, 2)
        self.conv_up0 = convreluT(40 + 40, 20, 6, 2)
        if inputs<=3:
            self.conv_up00 = convrelu(20+6+inputs, 20, 5, 2,1)
        else:
            self.conv_up00 = convrelu(20+10+inputs, 20, 5, 2,1)
        self.conv_up000 = convrelu(20+inputs, 1, 5, 2,1)
        self.Wlayer00 = convrelu(inputs+1, 20, 3, 1,1)
        self.Wlayer0 = convrelu(20, 30, 5, 2,2)
        self.Wlayer1 = convrelu(30, 40, 5, 2,2)
        self.Wlayer10 = convrelu(40, 50, 5, 2,1)
        self.Wlayer2 = convrelu(50, 60, 5, 2,2)
        self.Wlayer20 = convrelu(60, 70, 3, 1,1)
        self.Wlayer3 = convrelu(70, 90, 5, 2,2)
        self.Wlayer4 =convrelu(90, 110, 5, 2,2)
        self.Wlayer5 =convrelu(110, 150, 5, 2,2)
        self.Wconv_up5 =convreluT(150, 110, 4, 1)
        self.Wconv_up4 = convreluT(110+110, 90, 4, 1)
        self.Wconv_up3 = convreluT(90 + 90, 70, 4, 1)
        self.Wconv_up20 = convrelu(70 + 70, 60, 3, 1, 1)
        self.Wconv_up2 = convreluT(60 + 60, 50, 6, 2)
        self.Wconv_up10 = convrelu(50 + 50, 40, 5, 2, 1)
        self.Wconv_up1 = convreluT(40 + 40, 30, 6, 2)
        self.Wconv_up0 = convreluT(30 + 30, 20, 6, 2)
        self.Wconv_up00 = convrelu(20+20+inputs+1, 20, 5, 2,1)
        self.Wconv_up000 = convrelu(20+inputs+1, 1, 5, 2,1)

    def forward(self, input):
        input0=input[:,0:self.inputs,:,:]
        if self.phase=="firstU":
            layer00 = self.layer00(input0)
            layer0 = self.layer0(layer00)
            layer1 = self.layer1(layer0)
            layer10 = self.layer10(layer1)
            layer2 = self.layer2(layer10)
            layer20 = self.layer20(layer2)
            layer3 = self.layer3(layer20)
            layer4 = self.layer4(layer3)
            layer5 = self.layer5(layer4)
            layer4u = self.conv_up5(layer5)
            layer4u = torch.cat([layer4u, layer4], dim=1)
            layer3u = self.conv_up4(layer4u)
            layer3u = torch.cat([layer3u, layer3], dim=1)
            layer20u = self.conv_up3(layer3u)
            layer20u = torch.cat([layer20u, layer20], dim=1)
            layer2u = self.conv_up20(layer20u)
            layer2u = torch.cat([layer2u, layer2], dim=1)
            layer10u = self.conv_up2(layer2u)
            layer10u = torch.cat([layer10u, layer10], dim=1)
            layer1u = self.conv_up10(layer10u)
            layer1u = torch.cat([layer1u, layer1], dim=1)
            layer0u = self.conv_up1(layer1u)
            layer0u = torch.cat([layer0u, layer0], dim=1)
            layer00u = self.conv_up0(layer0u)
            layer00u = torch.cat([layer00u, layer00], dim=1)
            layer00u = torch.cat([layer00u,input0], dim=1)
            layer000u  = self.conv_up00(layer00u)
            layer000u = torch.cat([layer000u,input0], dim=1)
            output1  = self.conv_up000(layer000u)
            Winput=torch.cat([output1, input], dim=1).detach()
            Wlayer00 = self.Wlayer00(Winput).detach()
            Wlayer0 = self.Wlayer0(Wlayer00).detach()
            Wlayer1 = self.Wlayer1(Wlayer0).detach()
            Wlayer10 = self.Wlayer10(Wlayer1).detach()
            Wlayer2 = self.Wlayer2(Wlayer10).detach()
            Wlayer20 = self.Wlayer20(Wlayer2).detach()
            Wlayer3 = self.Wlayer3(Wlayer20).detach()
            Wlayer4 = self.Wlayer4(Wlayer3).detach()
            Wlayer5 = self.Wlayer5(Wlayer4).detach()
            Wlayer4u = self.Wconv_up5(Wlayer5).detach()
            Wlayer4u = torch.cat([Wlayer4u, Wlayer4], dim=1).detach()
            Wlayer3u = self.Wconv_up4(Wlayer4u).detach()
            Wlayer3u = torch.cat([Wlayer3u, Wlayer3], dim=1).detach()
            Wlayer20u = self.Wconv_up3(Wlayer3u).detach()
            Wlayer20u = torch.cat([Wlayer20u, Wlayer20], dim=1).detach()
            Wlayer2u = self.Wconv_up20(Wlayer20u).detach()
            Wlayer2u = torch.cat([Wlayer2u, Wlayer2], dim=1).detach()
            Wlayer10u = self.Wconv_up2(Wlayer2u).detach()
            Wlayer10u = torch.cat([Wlayer10u, Wlayer10], dim=1).detach()
            Wlayer1u = self.Wconv_up10(Wlayer10u).detach()
            Wlayer1u = torch.cat([Wlayer1u, Wlayer1], dim=1).detach()
            Wlayer0u = self.Wconv_up1(Wlayer1u).detach()
            Wlayer0u = torch.cat([Wlayer0u, Wlayer0], dim=1).detach()
            Wlayer00u = self.Wconv_up0(Wlayer0u).detach()
            Wlayer00u = torch.cat([Wlayer00u, Wlayer00], dim=1).detach()
            Wlayer00u = torch.cat([Wlayer00u,Winput], dim=1).detach()
            Wlayer000u  = self.Wconv_up00(Wlayer00u).detach()
            Wlayer000u = torch.cat([Wlayer000u,Winput], dim=1).detach()
            output2  = self.Wconv_up000(Wlayer000u).detach()
        else:
            layer00 = self.layer00(input0).detach()
            layer0 = self.layer0(layer00).detach()
            layer1 = self.layer1(layer0).detach()
            layer10 = self.layer10(layer1).detach()
            layer2 = self.layer2(layer10).detach()
            layer20 = self.layer20(layer2).detach()
            layer3 = self.layer3(layer20).detach()
            layer4 = self.layer4(layer3).detach()
            layer5 = self.layer5(layer4).detach()
            layer4u = self.conv_up5(layer5).detach()
            layer4u = torch.cat([layer4u, layer4], dim=1).detach()
            layer3u = self.conv_up4(layer4u).detach()
            layer3u = torch.cat([layer3u, layer3], dim=1).detach()
            layer20u = self.conv_up3(layer3u).detach()
            layer20u = torch.cat([layer20u, layer20], dim=1).detach()
            layer2u = self.conv_up20(layer20u).detach()
            layer2u = torch.cat([layer2u, layer2], dim=1).detach()
            layer10u = self.conv_up2(layer2u).detach()
            layer10u = torch.cat([layer10u, layer10], dim=1).detach()
            layer1u = self.conv_up10(layer10u).detach()
            layer1u = torch.cat([layer1u, layer1], dim=1).detach()
            layer0u = self.conv_up1(layer1u).detach()
            layer0u = torch.cat([layer0u, layer0], dim=1).detach()
            layer00u = self.conv_up0(layer0u).detach()
            layer00u = torch.cat([layer00u, layer00], dim=1).detach()
            layer00u = torch.cat([layer00u,input0], dim=1).detach()
            layer000u  = self.conv_up00(layer00u).detach()
            layer000u = torch.cat([layer000u,input0], dim=1).detach()
            output1  = self.conv_up000(layer000u).detach()
            Winput=torch.cat([output1, input], dim=1).detach()
            Wlayer00 = self.Wlayer00(Winput)
            Wlayer0 = self.Wlayer0(Wlayer00)
            Wlayer1 = self.Wlayer1(Wlayer0)
            Wlayer10 = self.Wlayer10(Wlayer1)
            Wlayer2 = self.Wlayer2(Wlayer10)
            Wlayer20 = self.Wlayer20(Wlayer2)
            Wlayer3 = self.Wlayer3(Wlayer20)
            Wlayer4 = self.Wlayer4(Wlayer3)
            Wlayer5 = self.Wlayer5(Wlayer4)
            Wlayer4u = self.Wconv_up5(Wlayer5)
            Wlayer4u = torch.cat([Wlayer4u, Wlayer4], dim=1)
            Wlayer3u = self.Wconv_up4(Wlayer4u)
            Wlayer3u = torch.cat([Wlayer3u, Wlayer3], dim=1)
            Wlayer20u = self.Wconv_up3(Wlayer3u)
            Wlayer20u = torch.cat([Wlayer20u, Wlayer20], dim=1)
            Wlayer2u = self.Wconv_up20(Wlayer20u)
            Wlayer2u = torch.cat([Wlayer2u, Wlayer2], dim=1)
            Wlayer10u = self.Wconv_up2(Wlayer2u)
            Wlayer10u = torch.cat([Wlayer10u, Wlayer10], dim=1)
            Wlayer1u = self.Wconv_up10(Wlayer10u)
            Wlayer1u = torch.cat([Wlayer1u, Wlayer1], dim=1)
            Wlayer0u = self.Wconv_up1(Wlayer1u)
            Wlayer0u = torch.cat([Wlayer0u, Wlayer0], dim=1)
            Wlayer00u = self.Wconv_up0(Wlayer0u)
            Wlayer00u = torch.cat([Wlayer00u, Wlayer00], dim=1)
            Wlayer00u = torch.cat([Wlayer00u,Winput], dim=1)
            Wlayer000u  = self.Wconv_up00(Wlayer00u)
            Wlayer000u = torch.cat([Wlayer000u,Winput], dim=1)
            output2  = self.Wconv_up000(Wlayer000u)
        return [output1,output2]
'''


def _load_verified_upstream_radiownet():
    src_sha = hashlib.sha256(UPSTREAM_RADIOWNET_SOURCE.strip().encode("utf-8")).hexdigest()
    if src_sha != EXPECTED_UPSTREAM_SRC_SHA256:
        raise RuntimeError(f"Upstream RadioWNet source SHA mismatch: {src_sha} != {EXPECTED_UPSTREAM_SRC_SHA256}")
    tree = ast.parse(UPSTREAM_RADIOWNET_SOURCE)
    if sys.version_info < (3, 12):
        actual = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        if actual != EXPECTED_UPSTREAM_AST_SHA256:
            raise RuntimeError(f"Upstream RadioWNet AST mismatch: {actual} != {EXPECTED_UPSTREAM_AST_SHA256}")
    ns = {"torch": torch, "nn": nn, "__name__": __name__}
    exec(compile(tree, "<verified_upstream_radiownet>", "exec"), ns)
    return ns["RadioWNet"]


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
# Architectures (strictly verified parameter counts)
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
    """Bottleneck self-attention supporting pe_mode in {'none', 'qkv_mlp', 'qk_only'}."""

    def __init__(self, dim: int = 512, num_heads: int = 8, pe_mode: str = "none") -> None:
        super().__init__()
        if pe_mode not in ("none", "qkv_mlp", "qk_only"):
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
        elif self.pe_mode == "qk_only":
            n1_pe = n1 + self.pos_embed
            attended, _ = self.attention(n1_pe, n1_pe, n1)
            flat = flat + attended
            flat = flat + self.mlp(self.norm2(flat))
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


class RadioStage(nn.Module):
    def __init__(self, inputs: int = 2, stage: str = "firstU") -> None:
        super().__init__()
        self.network = _load_verified_upstream_radiownet()(inputs=inputs, phase=stage)
        self.stage = stage
        for name, param in self.network.named_parameters():
            is_second = name.startswith("W")
            param.requires_grad_(is_second if stage == "secondU" else not is_second)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.network(inputs)
        return outputs[1 if self.stage == "secondU" else 0]


def build_model_verified(arch: str) -> nn.Module:
    if arch == "hybrid":
        model = HybridRadioUNet(inputs=3, pe_mode="none")
        expected = (9048001, 9048001)
    elif arch == "hybrid_2dpe":
        model = HybridRadioUNet(inputs=3, pe_mode="qkv_mlp")
        expected = (9048001, 9048001)
    elif arch == "hybrid_2dpe_qk":
        model = HybridRadioUNet(inputs=3, pe_mode="qk_only")
        expected = (9048001, 9048001)
    elif arch == "hybrid_coordconv":
        model = HybridRadioUNet(inputs=4, pe_mode="none")
        expected = (9048865, 9048865)
    elif arch == "radiounet_3ch_firstU":
        model = RadioStage(inputs=3, stage="firstU")
        expected = (13275315, 10921984)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    actual = (
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if actual != expected:
        raise RuntimeError(f"Param count mismatch for {arch}: {actual} != {expected}")
    return model


# ---------------------------------------------------------------------------
# Vectorized 2D ray-casting LOS & Protocol-2 Radial Monotonicity Losses
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_los_masks_for_map(
    building_u8: np.ndarray,
    tx_coords: np.ndarray,
    device: torch.device,
    num_steps: int = 512,
    tx_chunk: int = 16,
    step_chunk: int = 64,
) -> np.ndarray:
    H, W = building_u8.shape
    b_bool = torch.from_numpy(building_u8 > 127).to(device)
    outdoor = ~b_bool

    yy = torch.arange(H, device=device, dtype=torch.float32)[:, None]
    xx = torch.arange(W, device=device, dtype=torch.float32)[None, :]
    ts = torch.linspace(1.0 / num_steps, 1.0 - 1.0 / num_steps, num_steps - 1, device=device, dtype=torch.float32)

    N = len(tx_coords)
    out = np.zeros((N, H, W), dtype=bool)
    tx_t = torch.from_numpy(tx_coords.astype(np.float32)).to(device)
    yy_grid = yy.long().view(1, 1, H, 1)
    xx_grid = xx.long().view(1, 1, 1, W)

    for start in range(0, N, tx_chunk):
        end = min(start + tx_chunk, N)
        r0 = tx_t[start:end, 0].view(-1, 1, 1, 1)
        c0 = tx_t[start:end, 1].view(-1, 1, 1, 1)
        r0_i = r0.long().squeeze(1)
        c0_i = c0.long().squeeze(1)

        dr = yy.view(1, 1, H, 1) - r0
        dc = xx.view(1, 1, 1, W) - c0
        blocked = torch.zeros((end - start, H, W), dtype=torch.bool, device=device)
        for s0 in range(0, len(ts), step_chunk):
            t_seg = ts[s0:s0 + step_chunk].view(1, -1, 1, 1)
            rr = torch.round(r0 + t_seg * dr).long().clamp_(0, H - 1).expand(-1, -1, H, W)
            cc = torch.round(c0 + t_seg * dc).long().clamp_(0, W - 1).expand(-1, -1, H, W)
            is_tx = (rr == r0_i.unsqueeze(1)) & (cc == c0_i.unsqueeze(1))
            is_end = (rr == yy_grid) & (cc == xx_grid)
            hit = b_bool[rr, cc] & (~is_tx) & (~is_end)
            blocked |= hit.any(dim=1)
        los = outdoor.unsqueeze(0) & (~blocked)
        out[start:end] = los.cpu().numpy()
    return out


def _aligned_gradients(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    grad_x = tensor[:, :, :, :-1] - tensor[:, :, :, 1:]
    grad_y = tensor[:, :, :-1, :] - tensor[:, :, 1:, :]
    return grad_x[:, :, :-1, :], grad_y[:, :, :, :-1]


def compute_radial_regularizer(
    pred: torch.Tensor,
    inputs: torch.Tensor,
    mode: str,
    los_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mode == "none":
        return pred.new_zeros(())
    buildings = inputs[:, 0:1]
    distance = inputs[:, 2:3]
    grad_p_x, grad_p_y = _aligned_gradients(pred)
    grad_b_x, grad_b_y = _aligned_gradients(buildings)
    grad_d_x, grad_d_y = _aligned_gradients(distance)

    boundary_weight = torch.exp(-10.0 * torch.sqrt(grad_b_x.square() + grad_b_y.square() + 1e-8))
    grad_d_norm = torch.sqrt(grad_d_x.square() + grad_d_y.square()).clamp_min(1e-8)
    unit_d_x = grad_d_x / grad_d_norm
    unit_d_y = grad_d_y / grad_d_norm
    directional = grad_p_x * unit_d_x + grad_p_y * unit_d_y

    outdoor = (buildings[:, :, :-1, :-1] < 0.5).to(pred.dtype)
    valid_weight = boundary_weight * outdoor

    if mode == "radial_los_gated":
        if los_mask is None:
            raise RuntimeError("los_mask is required for radial_los_gated mode.")
        los_edge = los_mask[:, :, :-1, :-1] & los_mask[:, :, :-1, 1:] & los_mask[:, :, 1:, :-1]
        valid_weight = valid_weight * los_edge.to(pred.dtype)
    elif mode != "radial_unit_outdoor":
        raise ValueError(f"Unknown regularizer mode: {mode}")

    numerator = torch.sum(valid_weight * F.relu(directional))
    denominator = valid_weight.sum().clamp_min(1.0)
    return numerator / denominator


def lr_multiplier_p2(epoch_idx: int, total_epochs: int = 80, warmup_epochs: int = 5) -> float:
    if epoch_idx < warmup_epochs:
        return float(epoch_idx + 1) / float(max(1, warmup_epochs))
    progress = (epoch_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Lossless RAM / GPU-Resident Cache + Shared Disk Cache (/content/ram_cache_700.npz)
# ---------------------------------------------------------------------------
class RadioMapRAMCache:
    """Lossless uint8 cache with optional GPU residency (~3.64 GB) and fast local SSD disk cache."""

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
        self.los_packed: Optional[np.ndarray] = None

        # GPU-resident uint8 views (populated if move_to_gpu() is called)
        self.gpu_buildings: Optional[torch.Tensor] = None
        self.gpu_tx_coords: Optional[torch.Tensor] = None
        self.gpu_gains: Optional[torch.Tensor] = None
        self.gpu_los_packed: Optional[torch.Tensor] = None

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

        self.buggy_distance = (
            distance_transform_edt(np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)) / DISTANCE_SCALE
        ).astype(np.float32)

    def move_to_gpu(self, device: torch.device, quiet: bool = False) -> None:
        if device.type != "cuda" or self.gpu_gains is not None:
            return
        t0 = time.time()
        self.gpu_buildings = torch.from_numpy(self.buildings).to(device)
        self.gpu_tx_coords = torch.from_numpy(self.tx_coords).to(device)
        self.gpu_gains = torch.from_numpy(self.gains).to(device)
        if self.los_packed is not None:
            self.gpu_los_packed = torch.from_numpy(self.los_packed).to(device)
        vram_gb = (self.gpu_buildings.nbytes + self.gpu_tx_coords.nbytes + self.gpu_gains.nbytes) / (1024 ** 3)
        if not quiet:
            print(f"[GPUCache] Dataset resident in VRAM ({vram_gb:.2f} GB) in {time.time() - t0:.1f}s — zero DataLoader overhead!", flush=True)

    def ensure_los_cache(self, device: torch.device, quiet: bool = False) -> None:
        if self.los_packed is not None:
            if self.gpu_gains is not None and self.gpu_los_packed is None:
                self.gpu_los_packed = torch.from_numpy(self.los_packed).to(device)
            return
        n = len(self.mids)
        disk_cache = Path("/content/los_cache_700.npy") if (n == NUM_MAPS and Path("/content").is_dir()) else None
        if disk_cache is not None and disk_cache.is_file():
            self.los_packed = np.load(str(disk_cache))
            if not quiet:
                print(f"[LOSCache] Loaded precomputed LOS bitmasks from {disk_cache} ({self.los_packed.nbytes / (1024**2):.1f} MB).", flush=True)
            if self.gpu_gains is not None:
                self.gpu_los_packed = torch.from_numpy(self.los_packed).to(device)
            return
        t0 = time.time()
        if not quiet:
            print(f"[LOSCache] Precomputing 512-step 2D ray-cast LOS bitmasks for {n} maps on {device}...", flush=True)
        packed = np.zeros((n, NUM_TX, IMAGE_SIZE, IMAGE_SIZE // 8), dtype=np.uint8)
        iterator = range(n) if quiet else tqdm(range(n), desc="Precomputing LOS masks", leave=False)
        for slot in iterator:
            los_bool = compute_los_masks_for_map(self.buildings[slot], self.tx_coords[slot], device=device)
            packed[slot] = np.packbits(los_bool, axis=-1, bitorder="big")
        ref = compute_los_masks_for_map(self.buildings[0], self.tx_coords[0:1, 0], device=device)[0]
        rec = np.unpackbits(packed[0, 0], axis=-1, bitorder="big").astype(bool)
        assert np.array_equal(ref, rec), "LOS packbits/unpackbits mismatch!"
        shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
        gpu_rec = ((torch.from_numpy(packed[0, 0]).to(device).unsqueeze(-1) >> shifts) & 1).reshape(IMAGE_SIZE, IMAGE_SIZE).bool().cpu().numpy()
        assert np.array_equal(ref, gpu_rec), "GPU bit-unpacking mismatch!"
        self.los_packed = packed
        if disk_cache is not None:
            tmp = disk_cache.with_suffix(".npy.tmp")
            with tmp.open("wb") as f:
                np.save(f, packed)
            os.replace(str(tmp), str(disk_cache))
        if self.gpu_gains is not None:
            self.gpu_los_packed = torch.from_numpy(self.los_packed).to(device)
        if not quiet:
            print(f"[LOSCache] Ready in {time.time() - t0:.1f}s ({packed.nbytes / (1024**2):.1f} MB RAM, bit-exact verified).", flush=True)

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
    def __init__(self, cache: RadioMapRAMCache, map_ids: Sequence[int], include_los: bool = False) -> None:
        self.cache = cache
        self.map_ids = [int(m) for m in map_ids]
        self.slots = np.array([cache.mid_to_slot[m] for m in self.map_ids], dtype=np.int32)
        self.include_los = bool(include_los)
        if self.include_los and cache.los_packed is None:
            raise RuntimeError("include_los=True requires cache.ensure_los_cache() first.")

    def __len__(self) -> int:
        return len(self.map_ids) * NUM_TX

    def __getitem__(self, index: int):
        map_off, tx_i = divmod(int(index), NUM_TX)
        slot = int(self.slots[map_off])
        b_u8 = self.cache.buildings[slot]
        tx_rc = self.cache.tx_coords[slot, tx_i]
        g_u8 = self.cache.gains[slot, tx_i]
        los_p = self.cache.los_packed[slot, tx_i] if self.include_los else np.empty(0, dtype=np.uint8)
        return (
            torch.from_numpy(b_u8),
            torch.from_numpy(tx_rc),
            torch.from_numpy(g_u8),
            torch.from_numpy(los_p),
            int(index),
            int(self.map_ids[map_off]),
            int(tx_i),
        )


def assemble_batch_on_device(
    b_u8: torch.Tensor,
    tx_rc: torch.Tensor,
    g_u8: torch.Tensor,
    los_p: Optional[torch.Tensor],
    preprocess: str,
    channels: int,
    buggy_dist_t: torch.Tensor,
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    coord_y_t: torch.Tensor,
    coord_x_t: torch.Tensor,
    bit_shifts_t: torch.Tensor,
    need_los: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build exact float32 (inputs, target, optional los_mask) directly on GPU."""
    B = b_u8.shape[0]
    b_f = b_u8.to(device, non_blocking=True).float() if b_u8.device != device else b_u8.float()
    rc = tx_rc.to(device, non_blocking=True).long() if tx_rc.device != device else tx_rc.long()
    g_f = g_u8.to(device, non_blocking=True).float() if g_u8.device != device else g_u8.float()

    is_byte = preprocess.startswith("byte_")
    tx_f = torch.zeros((B, IMAGE_SIZE, IMAGE_SIZE), device=device, dtype=torch.float32)
    tx_f[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 255.0 if is_byte else 1.0
    if not is_byte:
        b_f = b_f / 255.0

    if preprocess == "unit_coordconv":
        assert channels == 4
        yc = coord_y_t.unsqueeze(0).expand(B, IMAGE_SIZE, IMAGE_SIZE)
        xc = coord_x_t.unsqueeze(0).expand(B, IMAGE_SIZE, IMAGE_SIZE)
        x_in = torch.stack((b_f, tx_f, yc, xc), dim=1)
    elif channels == 2:
        x_in = torch.stack((b_f, tx_f), dim=1)
    else:
        assert channels == 3
        if preprocess in ("unit_correct", "byte_correct", "byte_balanced_correct"):
            r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
            c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
            d_f = (torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE).float()
            if preprocess == "byte_balanced_correct":
                d_f = d_f * 255.0
        elif preprocess == "unit_logdist":
            r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
            c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
            dist_px = torch.sqrt((ys_t - r0).square() + (xs_t - c0).square())
            d_f = (torch.log1p(dist_px) / LOG_DISTANCE_DENOM).float()
        elif preprocess in ("unit_buggy", "byte_buggy"):
            d_f = buggy_dist_t.unsqueeze(0).expand(B, IMAGE_SIZE, IMAGE_SIZE)
        elif preprocess in ("unit_zero", "byte_zero"):
            d_f = torch.zeros((B, IMAGE_SIZE, IMAGE_SIZE), device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown preprocess: {preprocess}")
        x_in = torch.stack((b_f, tx_f, d_f), dim=1)

    target = g_f / 255.0
    target = torch.clamp(target, min=TARGET_THRESHOLD)
    target = ((target - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)).unsqueeze(1)

    los_mask = None
    if need_los:
        assert los_p is not None
        lp = los_p.to(device, non_blocking=True) if los_p.device != device else los_p
        los_mask = ((lp.unsqueeze(-1) >> bit_shifts_t) & 1).reshape(B, 1, IMAGE_SIZE, IMAGE_SIZE).bool()
    return x_in, target, los_mask


def iter_gpu_batches(
    cache: RadioMapRAMCache,
    map_ids: Sequence[int],
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    need_los: bool,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
):
    """Zero-DataLoader GPU-resident batch iterator matching DataLoader(RandomSampler) index order identically."""
    n_maps = len(map_ids)
    total = n_maps * NUM_TX
    slots_t = torch.tensor([cache.mid_to_slot[m] for m in map_ids], device=device, dtype=torch.long)
    map_ids_arr = np.asarray(map_ids, dtype=np.int32)

    if shuffle:
        # Match PyTorch DataLoader(shuffle=True, generator=generator) RandomSampler bit-for-bit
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

        b_u8 = cache.gpu_buildings[slot_idx]
        tx_rc = cache.gpu_tx_coords[slot_idx, tx_i]
        g_u8 = cache.gpu_gains[slot_idx, tx_i]
        los_p = cache.gpu_los_packed[slot_idx, tx_i] if need_los else None

        idx_np = perm_cpu[start:end].numpy()
        mo_np = idx_np // NUM_TX
        ti_np = idx_np % NUM_TX
        yield b_u8, tx_rc, g_u8, los_p, idx_np, map_ids_arr[mo_np], ti_np


# ---------------------------------------------------------------------------
# Reproducibility, IO helpers, and Phase 5 40-Run Queue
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


@dataclass(frozen=True)
class RunSpec:
    group: str
    arch: str
    preprocess: str
    channels: int
    seed: int
    protocol: str
    reg_mode: str
    reg_lambda: float
    rel_dir: str

    @property
    def epochs(self) -> int:
        return 80 if self.protocol == "P2" else 50


def build_queue(queue_name: str) -> List[RunSpec]:
    m1_pe_grid = [
        RunSpec("m1_pe_grid", "hybrid_2dpe", "unit_correct", 3, s, "P1", "none", 0.0,
                f"m1_pe_grid/hybrid_2dpe__unit_correct/seed_{s}")
        for s in SEEDS_3
    ] + [
        RunSpec("m1_pe_grid", "hybrid_2dpe", "unit_buggy", 3, s, "P1", "none", 0.0,
                f"m1_pe_grid/hybrid_2dpe__unit_buggy/seed_{s}")
        for s in SEEDS_3
    ]

    m2_radiounet_3ch = [
        RunSpec("m2_radiounet_3ch", "radiounet_3ch_firstU", "unit_correct", 3, s, "P1", "none", 0.0,
                f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_correct__firstU/seed_{s}")
        for s in SEEDS_3
    ] + [
        RunSpec("m2_radiounet_3ch", "radiounet_3ch_firstU", "unit_buggy", 3, s, "P1", "none", 0.0,
                f"m2_radiounet_3ch/upstream_radiownet_3ch__unit_buggy__firstU/seed_{s}")
        for s in SEEDS_3
    ]

    m3_pe_mechanism = [
        RunSpec("m3_pe_mechanism", "hybrid_2dpe_qk", "unit_zero", 3, s, "P1", "none", 0.0,
                f"m3_pe_mechanism/hybrid_2dpe_qk__unit_zero/seed_{s}")
        for s in SEEDS_3
    ] + [
        RunSpec("m3_pe_mechanism", "hybrid_coordconv", "unit_coordconv", 4, s, "P1", "none", 0.0,
                f"m3_pe_mechanism/hybrid_coordconv__4ch/seed_{s}")
        for s in SEEDS_3
    ]

    m4_scale_interv = [
        RunSpec("m4_scale_interv", "hybrid", "byte_balanced_correct", 3, s, "P1", "none", 0.0,
                f"m4_scale_interv/hybrid__byte_balanced_correct/seed_{s}")
        for s in SEEDS_3
    ]

    m7_los_prior = [
        RunSpec("m7_los_prior", "hybrid", "unit_correct", 3, s, "P2", "radial_los_gated", 0.3,
                f"m7_los_prior/hybrid__unit_correct__los_gated_lam0p3/seed_{s}")
        for s in SEEDS_3
    ] + [
        RunSpec("m7_los_prior", "hybrid", "unit_correct", 3, 42, "P2", "radial_unit_outdoor", 0.3,
                "m7_los_prior/calib_p2__unit_correct__uncond_lam0p3/seed_42")
    ]

    m9_log_dist = [
        RunSpec("m9_log_dist", "hybrid", "unit_logdist", 3, s, "P1", "none", 0.0,
                f"m9_log_dist/hybrid__unit_logdist/seed_{s}")
        for s in SEEDS_3
    ]

    m5_seeds_5 = [
        RunSpec("m5_seeds_5", "hybrid", cell, 3, s, "P1", "none", 0.0,
                f"m5_seeds_5/hybrid__{cell}/seed_{s}")
        for cell in ("byte_buggy", "byte_correct", "unit_buggy", "unit_correct", "unit_zero")
        for s in SEEDS_EXTRA_2
    ] + [
        RunSpec("m5_seeds_5", "hybrid_2dpe", "unit_zero", 3, s, "P1", "none", 0.0,
                f"m5_seeds_5/hybrid_2dpe__unit_zero/seed_{s}")
        for s in SEEDS_EXTRA_2
    ]

    mapping = {
        "m1_pe_grid": m1_pe_grid,
        "m2_radiounet_3ch": m2_radiounet_3ch,
        "m3_pe_mechanism": m3_pe_mechanism,
        "m4_scale_interv": m4_scale_interv,
        "m7_los_prior": m7_los_prior,
        "m9_log_dist": m9_log_dist,
        "m5_seeds_5": m5_seeds_5,
        "all": m1_pe_grid + m2_radiounet_3ch + m3_pe_mechanism + m4_scale_interv + m7_los_prior + m9_log_dist + m5_seeds_5,
    }
    if queue_name not in mapping:
        raise ValueError(f"Unknown queue '{queue_name}'. Choose from {list(mapping)}")
    return mapping[queue_name]


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    cache: RadioMapRAMCache,
    map_ids: Sequence[int],
    spec: RunSpec,
    buggy_dist_t: torch.Tensor,
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    coord_y_t: torch.Tensor,
    coord_x_t: torch.Tensor,
    bit_shifts_t: torch.Tensor,
    device: torch.device,
    use_amp: bool = False,
    eval_bs: int = 64,
    workers: int = 0,
    collect_per_sample: bool = False,
    max_batches: int = 0,
) -> Tuple[dict, List[dict]]:
    model.eval()
    sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    abs_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    csq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    reg_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    total_pixels = 0
    total_samples = 0
    rows: List[dict] = []
    need_los = spec.reg_mode == "radial_los_gated"

    if cache.gpu_gains is not None:
        batch_iter = iter_gpu_batches(cache, map_ids, eval_bs, shuffle=False, drop_last=False, need_los=need_los, device=device)
    else:
        ds = CachedRadioMapDataset(cache, map_ids, include_los=need_los)
        batch_iter = DataLoader(ds, batch_size=eval_bs, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"))

    for b_idx, (b_u8, tx_rc, g_u8, los_p, s_idx, map_id, tx_i) in enumerate(batch_iter):
        if max_batches and b_idx >= max_batches:
            break
        x_in, target, los_m = assemble_batch_on_device(
            b_u8, tx_rc, g_u8, los_p, spec.preprocess, spec.channels,
            buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t, need_los, device
        )
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(x_in)
            reg_val = compute_radial_regularizer(pred, x_in, spec.reg_mode, los_m)

        pred_f = pred.float()
        diff = pred_f - target
        sq = diff.square()
        ab = diff.abs()
        csq = (pred_f.clamp(0.0, 1.0) - target).square()

        bs = int(target.shape[0])
        sq_sum_t += sq.sum(dtype=torch.float64)
        abs_sum_t += ab.sum(dtype=torch.float64)
        csq_sum_t += csq.sum(dtype=torch.float64)
        reg_sum_t += reg_val.double() * bs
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
    reg_sum = float(reg_sum_t.item())
    summary = {
        "samples": total_samples,
        "pixels": total_pixels,
        "mse_normalized": sq_sum / max(total_pixels, 1),
        "rmse_db": math.sqrt(sq_sum / max(total_pixels, 1)) * DB_RANGE,
        "mae_db": (abs_sum / max(total_pixels, 1)) * DB_RANGE,
        "rmse_db_clamped": math.sqrt(clamped_sq_sum / max(total_pixels, 1)) * DB_RANGE,
        "regularizer": reg_sum / max(total_samples, 1),
    }
    return summary, rows


def is_run_complete(run_dir: Path, expected_epochs: int) -> bool:
    req = ("manifest.json", "metrics.json", "history.csv", "test_per_sample.csv", "best.pt")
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


def run_single_experiment(
    spec: RunSpec,
    cache: RadioMapRAMCache,
    splits: Dict[str, List[int]],
    output_root: Path,
    device: torch.device,
    workers: int = 2,
    eval_bs: int = 64,
    smoke: bool = False,
    keep_last: bool = False,
    log_prefix: str = "",
) -> None:
    epochs = spec.epochs
    run_dir = output_root / spec.rel_dir
    if not smoke and is_run_complete(run_dir, epochs):
        m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        print(f"{log_prefix}[SKIP COMPLETE] {spec.rel_dir} | best_ep={m['best_epoch']} val={m['val']['rmse_db']:.4f} test={m['test']['rmse_db']:.4f} dB", flush=True)
        return

    need_los = spec.reg_mode == "radial_los_gated"
    if need_los:
        cache.ensure_los_cache(device)

    run_dir.mkdir(parents=True, exist_ok=True)
    set_reproducibility(spec.seed)
    model = build_model_verified(spec.arch).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]

    use_amp = (spec.protocol == "P2") and (device.type == "cuda")
    if spec.protocol == "P2":
        optimizer = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: lr_multiplier_p2(ep, epochs, 5))
    else:
        optimizer = torch.optim.Adam(trainable, lr=1e-4, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else torch.amp.GradScaler("cpu", enabled=False)

    buggy_dist_t = torch.from_numpy(cache.buggy_distance).to(device)
    ys_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, IMAGE_SIZE, 1)
    xs_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, 1, IMAGE_SIZE)
    coord_y_t = (torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32) / 255.0).view(IMAGE_SIZE, 1).expand(IMAGE_SIZE, IMAGE_SIZE)
    coord_x_t = (torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32) / 255.0).view(1, IMAGE_SIZE).expand(IMAGE_SIZE, IMAGE_SIZE)
    bit_shifts_t = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    if smoke:
        gen = torch.Generator().manual_seed(spec.seed)
        if cache.gpu_gains is not None:
            tr_iter = iter_gpu_batches(cache, splits["train"], 15, shuffle=True, drop_last=True, need_los=need_los, device=device, generator=gen)
        else:
            tr_ds = CachedRadioMapDataset(cache, splits["train"], include_los=need_los)
            tr_iter = DataLoader(tr_ds, batch_size=15, shuffle=True, drop_last=True, num_workers=0, generator=gen)
        model.train()
        t0 = time.time()
        last_reg = 0.0
        for step, (b_u8, tx_rc, g_u8, los_p, _, _, _) in enumerate(tr_iter):
            if step >= 4:
                break
            x_in, target, los_m = assemble_batch_on_device(
                b_u8, tx_rc, g_u8, los_p, spec.preprocess, spec.channels,
                buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t, need_los, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(x_in)
                mse = F.mse_loss(pred, target)
                reg = compute_radial_regularizer(pred, x_in, spec.reg_mode, los_m)
                loss = mse + spec.reg_lambda * reg
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = float(torch.sqrt(sum(p.grad.float().square().sum() for p in trainable if p.grad is not None)).item())
            assert math.isfinite(float(loss.item())) and gnorm > 0.0, f"Invalid loss/grad in smoke: {loss.item()}, {gnorm}"
            scaler.step(optimizer)
            scaler.update()
            last_reg = float(reg.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        val_m, _ = evaluate_split(
            model, cache, splits["val"], spec, buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t,
            device, use_amp=use_amp, eval_bs=16, workers=0, max_batches=2
        )
        print(
            f"{log_prefix}[SMOKE PASS] {spec.rel_dir} ({spec.protocol}, gpu_cache={cache.gpu_gains is not None}) | "
            f"4 steps in {dt:.2f}s | mse={mse.item():.5f} reg={last_reg:.5f} gnorm={gnorm:.4f} val2={val_m['rmse_db']:.3f} dB",
            flush=True,
        )
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return

    manifest = {
        "schema": "access-phase5-planC-v2",
        "run_spec": {
            "group": spec.group,
            "arch": spec.arch,
            "preprocess": spec.preprocess,
            "channels": spec.channels,
            "seed": spec.seed,
            "protocol": spec.protocol,
            "reg_mode": spec.reg_mode,
            "reg_lambda": spec.reg_lambda,
            "rel_dir": spec.rel_dir,
        },
        "training": {
            "epochs": epochs,
            "optimizer": "AdamW" if spec.protocol == "P2" else "Adam",
            "lr": 5e-4 if spec.protocol == "P2" else 1e-4,
            "weight_decay": 1e-4 if spec.protocol == "P2" else 0.0,
            "scheduler": "warmup_cosine_5ep" if spec.protocol == "P2" else "fixed",
            "batch_size": 15,
            "eval_batch_size": eval_bs,
            "drop_last": True,
            "amp": use_amp,
            "gpu_cache": cache.gpu_gains is not None,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic": True,
            "split_mode": "legacy",
            "split_sha256": EXPECTED_SPLIT_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_src_sha256": EXPECTED_UPSTREAM_SRC_SHA256,
        },
        "parameters": {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in trainable),
        },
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
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_rmse = float(ckpt["best_val_rmse"])
        best_epoch = int(ckpt["best_epoch"])
        with history_path.open(encoding="utf-8", newline="") as f:
            history_rows = [row for row in csv.DictReader(f) if int(row["epoch"]) < start_epoch]
        print(f"{log_prefix}[RESUME] {spec.rel_dir} from epoch {start_epoch}/{epochs} (best={best_val_rmse:.4f}@{best_epoch})", flush=True)
    else:
        print(f"{log_prefix}[START]  {spec.rel_dir} (arch={spec.arch}, prep={spec.preprocess}, proto={spec.protocol}, seed={spec.seed})", flush=True)

    t_start_run = time.time()
    history_fields = [
        "epoch", "lr", "train_mse", "train_reg", "train_samples",
        "val_rmse_db", "val_mae_db", "val_mse_normalized", "val_reg", "epoch_seconds",
    ]
    train_ds = None if cache.gpu_gains is not None else CachedRadioMapDataset(cache, splits["train"], include_los=need_los)

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator().manual_seed(spec.seed * 1000 + epoch)
        if cache.gpu_gains is not None:
            tr_iter = iter_gpu_batches(cache, splits["train"], 15, shuffle=True, drop_last=True, need_los=need_los, device=device, generator=gen)
        else:
            tr_iter = DataLoader(
                train_ds, batch_size=15, shuffle=True, drop_last=True,
                num_workers=workers, pin_memory=(device.type == "cuda"),
                worker_init_fn=seed_worker, generator=gen,
            )

        model.train()
        tr_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_reg_sum_t = torch.zeros((), device=device, dtype=torch.float64)
        tr_samples = 0
        for b_u8, tx_rc, g_u8, los_p, _, _, _ in tr_iter:
            x_in, target, los_m = assemble_batch_on_device(
                b_u8, tx_rc, g_u8, los_p, spec.preprocess, spec.channels,
                buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t, need_los, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(x_in)
                mse = F.mse_loss(pred, target)
                reg = compute_radial_regularizer(pred, x_in, spec.reg_mode, los_m)
                loss = mse + spec.reg_lambda * reg
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(target.shape[0])
            tr_sq_sum_t += mse.detach().double() * bs
            tr_reg_sum_t += reg.detach().double() * bs
            tr_samples += bs

        scheduler.step()
        train_mse = float(tr_sq_sum_t.item()) / max(tr_samples, 1)
        train_reg = float(tr_reg_sum_t.item()) / max(tr_samples, 1)
        val_m, _ = evaluate_split(
            model, cache, splits["val"], spec, buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t,
            device, use_amp=use_amp, eval_bs=eval_bs, workers=workers
        )
        ep_sec = time.time() - t_ep

        is_best = val_m["rmse_db"] < best_val_rmse
        if is_best:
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
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "run_spec": manifest["run_spec"],
        })

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_mse": train_mse,
            "train_reg": train_reg,
            "train_samples": tr_samples,
            "val_rmse_db": val_m["rmse_db"],
            "val_mae_db": val_m["mae_db"],
            "val_mse_normalized": val_m["mse_normalized"],
            "val_reg": val_m["regularizer"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history_rows.append(row)
        tmp_hist = history_path.with_suffix(".csv.tmp")
        with tmp_hist.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_fields)
            writer.writeheader()
            writer.writerows(history_rows)
        os.replace(str(tmp_hist), str(history_path))

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        reg_str = f" reg={train_reg:.5f}" if spec.reg_mode != "none" else ""
        msg = (
            f"[{ts}] {spec.rel_dir} ep={epoch:02d}/{epochs} lr={current_lr:.1e} "
            f"train_mse={train_mse:.6f}{reg_str} val_rmse={val_m['rmse_db']:.4f} "
            f"best={best_val_rmse:.4f}@{best_epoch} ({ep_sec:.1f}s)"
        )
        print(f"{log_prefix}{msg}", flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    best_ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)
    val_best_m, _ = evaluate_split(
        model, cache, splits["val"], spec, buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t,
        device, use_amp=use_amp, eval_bs=eval_bs, workers=workers
    )
    test_best_m, test_rows = evaluate_split(
        model, cache, splits["test"], spec, buggy_dist_t, ys_t, xs_t, coord_y_t, coord_x_t, bit_shifts_t,
        device, use_amp=use_amp, eval_bs=eval_bs, workers=workers, collect_per_sample=True
    )

    csv_path = run_dir / "test_per_sample.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_index", "map_id", "tx_index", "rmse_db_raw", "mae_db_raw", "rmse_db_clamped"]
        )
        writer.writeheader()
        writer.writerows(test_rows)
    os.replace(str(tmp_csv), str(csv_path))

    metrics_payload = {
        "status": "complete",
        "run_spec": manifest["run_spec"],
        "best_epoch": best_epoch,
        "val": val_best_m,
        "test": test_best_m,
        "elapsed_seconds_this_invocation": time.time() - t_start_run,
    }
    atomic_write_json(run_dir / "metrics.json", metrics_payload)

    if not keep_last and last_ckpt_path.is_file():
        last_ckpt_path.unlink()

    done_msg = (
        f"[COMPLETE] {spec.rel_dir} | best_ep={best_epoch} "
        f"val_rmse={val_best_m['rmse_db']:.4f} test_rmse={test_best_m['rmse_db']:.4f} "
        f"test_mae={test_best_m['mae_db']:.4f} dB"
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
            "group": sp.group,
            "arch": sp.arch,
            "preprocess": sp.preprocess,
            "channels": sp.channels,
            "protocol": sp.protocol,
            "reg_mode": sp.reg_mode,
            "reg_lambda": sp.reg_lambda,
            "seed": sp.seed,
            "best_epoch": m["best_epoch"],
            "val_rmse_db": m["val"]["rmse_db"],
            "test_rmse_db": m["test"]["rmse_db"],
            "test_mae_db": m["test"]["mae_db"],
            "test_rmse_clamped_db": m["test"]["rmse_db_clamped"],
        })
    if not rows:
        return
    sum_dir = output_root / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)
    tmp_r = sum_dir / "phase5_runs.csv.tmp"
    with tmp_r.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(str(tmp_r), str(sum_dir / "phase5_runs.csv"))

    grouped: Dict[Tuple, List[dict]] = {}
    for r in rows:
        key = (r["group"], r["arch"], r["preprocess"], r["channels"], r["protocol"], r["reg_mode"], r["reg_lambda"])
        grouped.setdefault(key, []).append(r)
    sum_rows = []
    for (grp, arch, prep, ch, proto, rmode, rlam), items in grouped.items():
        rmses = [x["test_rmse_db"] for x in items]
        maes = [x["test_mae_db"] for x in items]
        vals = [x["val_rmse_db"] for x in items]
        n = len(items)
        sum_rows.append({
            "group": grp,
            "arch": arch,
            "preprocess": prep,
            "channels": ch,
            "protocol": proto,
            "reg_mode": rmode,
            "reg_lambda": rlam,
            "n": n,
            "val_rmse_mean": float(np.mean(vals)),
            "val_rmse_std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
            "test_rmse_mean": float(np.mean(rmses)),
            "test_rmse_std": float(np.std(rmses, ddof=1)) if n > 1 else 0.0,
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_std": float(np.std(maes, ddof=1)) if n > 1 else 0.0,
        })
    tmp_s = sum_dir / "phase5_summary.csv.tmp"
    with tmp_s.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    os.replace(str(tmp_s), str(sum_dir / "phase5_summary.csv"))
    print(f"[SUMMARY] Updated {sum_dir / 'phase5_summary.csv'} ({len(rows)}/{len(all_specs)} runs complete).", flush=True)


def launch_parallel_workers(args: argparse.Namespace, queue: List[RunSpec]) -> None:
    """Pre-warm shared SSD/LOS caches once, then run K disjoint workers concurrently on the same GPU."""
    pending = [sp for sp in queue if not is_run_complete(args.output_root / sp.rel_dir, sp.epochs)]
    if not pending:
        print("[PARALLEL] All runs in queue are already complete!", flush=True)
        aggregate_completed(args.output_root)
        return

    k = min(int(args.parallel), len(pending))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PARALLEL] Launching {k} concurrent workers on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} for {len(pending)} pending runs...", flush=True)

    # Pre-warm SSD cache + LOS cache ONCE in parent so workers never duplicate work or race
    warm_cache = RadioMapRAMCache(args.data_root)
    warm_cache.verify_pixel_exactness()
    if any(sp.reg_mode == "radial_los_gated" for sp in pending):
        warm_cache.ensure_los_cache(device)
    del warm_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Round-robin disjoint partition so every worker gets a balanced mix of run lengths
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
        time.sleep(2.0)  # Stagger startup by 2s so VRAM allocations don't spike simultaneously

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
    parser = argparse.ArgumentParser(description="Colab PRO 6000 / H100 Phase 5 (40-run) v2 fast trainer.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--queue",
        choices=("all", "m1_pe_grid", "m2_radiounet_3ch", "m3_pe_mechanism", "m4_scale_interv", "m7_los_prior", "m9_log_dist", "m5_seeds_5"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=1, help="Number of concurrent training workers on the same GPU (e.g., 3 on 96GB PRO 6000).")
    parser.add_argument("--gpu-cache", action="store_true", help="Force GPU-resident uint8 dataset cache (~3.64 GB VRAM per worker).")
    parser.add_argument("--no-gpu-cache", action="store_true", help="Disable auto GPU-resident cache even on >=24 GB GPUs.")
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
                extra = f" | test_rmse={m['test']['rmse_db']:.4f} dB (best_ep={m['best_epoch']})"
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
            key = (sp.group, sp.arch, sp.preprocess, sp.protocol, sp.reg_mode)
            if key in seen:
                continue
            seen.add(key)
            run_single_experiment(sp, cache, smoke_splits, args.output_root, device, workers=0, eval_bs=16, smoke=True)
        print(f"[SMOKE ALL PASSED] Verified {len(seen)} distinct configurations cleanly (gpu_cache={cache.gpu_gains is not None})!", flush=True)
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
