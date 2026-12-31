"""Self-contained, RAM-cached, resumable Colab H100 training engine for Phase 4 controlled multi-backbone studies.

Runs strictly isolated supplementary studies under the EXACT frozen training protocol:
  - RadioMapSeer DPM, legacy split 501/100/99 maps (40,080 / 8,000 / 7,920 samples)
  - Verified legacy split SHA-256: 8228c3cd5e8cdf964f2ff8829b063574bd6ebd04009f5f8f2969ff350cc9d6b8
  - Optimizer: Adam, lr=1e-4, weight_decay=0.0, pure MSE, 50 epochs, batch_size=15 (drop_last=True), eval_batch_size=16
  - Precision: FP32 (no AMP), matmul.allow_tf32=False, cudnn.allow_tf32=True (matching local PyTorch 2.6 RTX 4070 runs)
  - Selection: minimum validation RMSE (dB, raw unclamped, x80 scale, target threshold 0.2)
  - Fixed seeds: 42, 123, 3407

Phase 4 Queues (priority order):
  1) calib             : 1 run  - HybridRadioUNet (unit_correct, seed 42) -> Cross-hardware H100 vs RTX 4070 calibration
  2) m1_pe             : 3 runs - HybridRadioUNet + 2D-PE (unit_zero, 3 seeds) -> Causal verification of 2D PE grounding
  3) m3_radiounet_byte : 3 runs - Upstream RadioWNet firstU (2ch byte scale, 3 seeds) -> Cross-backbone scale sensitivity
  4) m2_cnn            : 9 runs - CNNOnly (byte_buggy, byte_correct, unit_buggy, 3 seeds) -> Complete CNN 2x2 factorial

Lossless In-Memory RAM Cache (~3.64 GB uint8 RAM):
  Eliminates 120,000+ PNG reads/epoch and 40,000+ SciPy EDT calls/epoch while asserting 0.000000 max pixel
  difference against raw disk PNG + SciPy distance_transform_edt at startup!

Every completed epoch atomically writes last.pt, best.pt, history.csv, and run.log to --output-root
(e.g., Google Drive), allowing effortless auto-resume across Colab disconnects.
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
import sys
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
from torch.utils.data import DataLoader, Dataset
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, *args, **kwargs):
        return it


# ---------------------------------------------------------------------------
# Frozen protocol constants & verified cryptographic contracts
# ---------------------------------------------------------------------------
DB_RANGE = 80.0
IMAGE_SIZE = 256
DISTANCE_SCALE = 362.0
TARGET_THRESHOLD = 0.2
NUM_MAPS = 700
NUM_TX = 80
MAP_SHUFFLE_SEED = 42
SEEDS = (42, 123, 3407)

EXPECTED_SPLIT_SHA256 = "8228c3cd5e8cdf964f2ff8829b063574bd6ebd04009f5f8f2969ff350cc9d6b8"
EXPECTED_UPSTREAM_AST_SHA256 = "18fc94e0a37b16c2931b3ee172ecfc77d02e85df2cad3ede4d7ae018a84dc752"
EXPECTED_UPSTREAM_SRC_SHA256 = "caf4eb93d57e397f2faf28c01417817dc6122379340d78c395fd18255229e990"
UPSTREAM_COMMIT = "36ab70663443af615c37051ce97da14d04925c7a"


# Exact verified upstream RadioUNet helpers + RadioWNet (commit 36ab70663443af615c37051ce97da14d04925c7a)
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
    # Source hash is Python-version-independent and verified in Py3.9 to match EXPECTED_UPSTREAM_AST_SHA256.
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
# Architectures (exact parameter-verified definitions)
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
    """Fixed 2D sinusoidal positional encoding of shape (1, height*width, dim), zero learnable params."""
    assert dim % 4 == 0
    d_quarter = dim // 4
    omega = torch.arange(d_quarter, dtype=torch.float32) / float(d_quarter)
    omega = 1.0 / (10000.0 ** omega)  # (d/4,)

    grid_y = torch.arange(height, dtype=torch.float32)
    grid_x = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    yy = yy.reshape(-1, 1)  # (H*W, 1)
    xx = xx.reshape(-1, 1)  # (H*W, 1)

    emb_y = torch.cat([torch.sin(yy * omega), torch.cos(yy * omega)], dim=1)  # (H*W, dim/2)
    emb_x = torch.cat([torch.sin(xx * omega), torch.cos(xx * omega)], dim=1)  # (H*W, dim/2)
    return torch.cat([emb_y, emb_x], dim=1).unsqueeze(0)  # (1, H*W, dim)


class TransformerBottleneck(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, use_2d_pe: bool = False) -> None:
        super().__init__()
        self.use_2d_pe = bool(use_2d_pe)
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        if self.use_2d_pe:
            self.register_buffer("pos_embed", build_2d_sincos_pos_embed(16, 16, dim), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        flat = x.flatten(2).transpose(1, 2)
        if self.use_2d_pe:
            normalized = self.norm1(flat) + self.pos_embed
            attended, _ = self.attention(normalized, normalized, normalized)
            flat = flat + attended
            flat = flat + self.mlp(self.norm2(flat) + self.pos_embed)
        else:
            normalized = self.norm1(flat)
            attended, _ = self.attention(normalized, normalized, normalized)
            flat = flat + attended
            flat = flat + self.mlp(self.norm2(flat))
        return flat.transpose(1, 2).reshape(batch, channels, height, width)


class HybridRadioUNet(nn.Module):
    def __init__(self, inputs: int = 3, use_2d_pe: bool = False) -> None:
        super().__init__()
        self.layer0 = conv_relu(inputs, 64, kernel=3, padding=1, pool=2)
        self.layer1 = conv_relu(64, 128, kernel=3, padding=1, pool=2)
        self.layer2 = conv_relu(128, 256, kernel=3, padding=1, pool=2)
        self.layer3 = conv_relu(256, 512, kernel=3, padding=1, pool=2)
        self.transformer = TransformerBottleneck(dim=512, num_heads=8, use_2d_pe=use_2d_pe)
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


class CNNOnly(HybridRadioUNet):
    def __init__(self) -> None:
        super().__init__(inputs=3, use_2d_pe=False)
        self.transformer = nn.Identity()


class RadioStage(nn.Module):
    def __init__(self, stage: str = "firstU") -> None:
        super().__init__()
        self.network = _load_verified_upstream_radiownet()(inputs=2, phase=stage)
        self.stage = stage
        for name, param in self.network.named_parameters():
            is_second = name.startswith("W")
            param.requires_grad_(is_second if stage == "secondU" else not is_second)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.network(inputs)
        return outputs[1 if self.stage == "secondU" else 0]


def build_model_verified(arch: str) -> nn.Module:
    if arch == "hybrid":
        model = HybridRadioUNet(inputs=3, use_2d_pe=False)
        expected = (9048001, 9048001)
    elif arch == "hybrid_2dpe":
        model = HybridRadioUNet(inputs=3, use_2d_pe=True)
        expected = (9048001, 9048001)
    elif arch == "cnn":
        model = CNNOnly()
        expected = (5895617, 5895617)
    elif arch == "radiounet_firstU":
        model = RadioStage("firstU")
        expected = (13274031, 10921405)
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
# Lossless In-Memory RAM Cache (~3.64 GB uint8) + Pixel-Exact Self-Check
# ---------------------------------------------------------------------------
class RadioMapRAMCache:
    """Loads all 700 maps (buildings + Tx coords + DPM gains) into uint8 RAM (~3.64 GB) once."""

    def __init__(self, data_root: Path, map_ids_to_load: Optional[Sequence[int]] = None) -> None:
        self.data_root = Path(data_root).resolve()
        self.b_dir = self.data_root / "png" / "buildings_complete"
        self.tx_dir = self.data_root / "png" / "antennas"
        self.g_dir = self.data_root / "gain" / "DPM"

        mids = sorted(set(int(m) for m in (map_ids_to_load if map_ids_to_load is not None else range(1, NUM_MAPS + 1))))
        self.mid_to_slot = {m: i for i, m in enumerate(mids)}
        n = len(mids)
        t0 = time.time()
        print(f"[RAMCache] Loading {n} maps ({n * NUM_TX:,} samples) into lossless uint8 RAM...")

        self.buildings = np.zeros((n, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        self.tx_coords = np.zeros((n, NUM_TX, 2), dtype=np.int16)
        self.gains = np.zeros((n, NUM_TX, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

        for slot, mid in enumerate(tqdm(mids, desc="Caching RadioMapSeer DPM", leave=False)):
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
                g = np.asarray(io.imread(str(self.g_dir / f"{mid}_{ti}.png")), dtype=np.uint8)
                self.gains[slot, ti] = g

        self.buggy_distance = (
            distance_transform_edt(np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)) / DISTANCE_SCALE
        ).astype(np.float32)

        ram_gb = (self.buildings.nbytes + self.tx_coords.nbytes + self.gains.nbytes) / (1024 ** 3)
        print(f"[RAMCache] Ready in {time.time() - t0:.1f}s ({ram_gb:.2f} GB RAM).")

    def verify_pixel_exactness(self) -> None:
        """Assert 0.000000 max pixel diff vs direct disk PNG + SciPy distance_transform_edt."""
        ys, xs = np.meshgrid(np.arange(IMAGE_SIZE, dtype=np.float64), np.arange(IMAGE_SIZE, dtype=np.float64), indexing="ij")
        sample_mids = list(self.mid_to_slot.keys())[:8]
        for mid in sample_mids:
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
        print("[RAMCache] Pixel-exactness verified: max |RAM - Disk/SciPy EDT| == 0.000000.")


class CachedRadioMapDataset(Dataset):
    """Lightweight index dataset; tensor assembly happens cleanly on GPU or CPU with bit-exact math."""

    def __init__(self, cache: RadioMapRAMCache, map_ids: Sequence[int]) -> None:
        self.cache = cache
        self.map_ids = [int(m) for m in map_ids]
        self.slots = np.array([cache.mid_to_slot[m] for m in self.map_ids], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.map_ids) * NUM_TX

    def __getitem__(self, index: int):
        map_off, tx_i = divmod(int(index), NUM_TX)
        slot = int(self.slots[map_off])
        b_u8 = self.cache.buildings[slot]
        tx_rc = self.cache.tx_coords[slot, tx_i]
        g_u8 = self.cache.gains[slot, tx_i]
        return (
            torch.from_numpy(b_u8),       # uint8 (256, 256)
            torch.from_numpy(tx_rc),      # int16 (2,)
            torch.from_numpy(g_u8),       # uint8 (256, 256)
            int(index),
            int(self.map_ids[map_off]),
            int(tx_i),
        )


def assemble_batch_on_device(
    b_u8: torch.Tensor,
    tx_rc: torch.Tensor,
    g_u8: torch.Tensor,
    preprocess: str,
    channels: int,
    buggy_dist_t: torch.Tensor,
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact float32 (inputs, target) directly on GPU with zero CPU EDT overhead."""
    B = b_u8.shape[0]
    b_f = b_u8.to(device, non_blocking=True).float()
    rc = tx_rc.to(device, non_blocking=True).long()
    g_f = g_u8.to(device, non_blocking=True).float()

    is_byte = preprocess.startswith("byte_")
    dist_mode = preprocess.split("_", 1)[1]  # buggy / correct / zero

    tx_f = torch.zeros((B, IMAGE_SIZE, IMAGE_SIZE), device=device, dtype=torch.float32)
    tx_f[torch.arange(B, device=device), rc[:, 0], rc[:, 1]] = 255.0 if is_byte else 1.0
    if not is_byte:
        b_f = b_f / 255.0

    if channels == 2:
        x_in = torch.stack((b_f, tx_f), dim=1)
    else:
        if dist_mode == "correct":
            r0 = rc[:, 0].to(torch.float64).view(B, 1, 1)
            c0 = rc[:, 1].to(torch.float64).view(B, 1, 1)
            d_f = (torch.sqrt((ys_t - r0).square() + (xs_t - c0).square()) / DISTANCE_SCALE).float()
        elif dist_mode == "buggy":
            d_f = buggy_dist_t.unsqueeze(0).expand(B, IMAGE_SIZE, IMAGE_SIZE)
        elif dist_mode == "zero":
            d_f = torch.zeros((B, IMAGE_SIZE, IMAGE_SIZE), device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown dist_mode: {dist_mode}")
        x_in = torch.stack((b_f, tx_f, d_f), dim=1)

    target = g_f / 255.0
    target = torch.clamp(target, min=TARGET_THRESHOLD)
    target = ((target - TARGET_THRESHOLD) / (1.0 - TARGET_THRESHOLD)).unsqueeze(1)
    return x_in, target


# ---------------------------------------------------------------------------
# Reproducibility, IO helpers, and Task Queue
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
    rel_dir: str


def build_queue(queue_name: str) -> List[RunSpec]:
    calib = [
        RunSpec("calib", "hybrid", "unit_correct", 3, 42, "calib_h100/hybrid__unit_correct/seed_42"),
    ]
    m1_pe = [
        RunSpec("m1_pe", "hybrid_2dpe", "unit_zero", 3, s, f"m1_hybrid_2dpe/hybrid_2dpe__unit_zero/seed_{s}")
        for s in SEEDS
    ]
    m3_rad = [
        RunSpec("m3_radiounet_byte", "radiounet_firstU", "byte_zero", 2, s, f"m3_radiounet_byte/upstream_radiownet_2ch__byte__firstU/seed_{s}")
        for s in SEEDS
    ]
    m2_cnn = [
        RunSpec("m2_cnn", "cnn", cell, 3, s, f"m2_cnn_factorial/cnn_identity__{cell}__single/seed_{s}")
        for cell in ("unit_buggy", "byte_correct", "byte_buggy")
        for s in SEEDS
    ]
    mapping = {
        "calib": calib,
        "m1_pe": m1_pe,
        "m3_radiounet_byte": m3_rad,
        "m2_cnn": m2_cnn,
        "all": calib + m1_pe + m3_rad + m2_cnn,
    }
    if queue_name not in mapping:
        raise ValueError(f"Unknown queue '{queue_name}'. Choose from {list(mapping)}")
    return mapping[queue_name]


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    spec: RunSpec,
    buggy_dist_t: torch.Tensor,
    ys_t: torch.Tensor,
    xs_t: torch.Tensor,
    device: torch.device,
    collect_per_sample: bool = False,
    max_batches: int = 0,
) -> Tuple[dict, List[dict]]:
    model.eval()
    sq_sum = 0.0
    abs_sum = 0.0
    clamped_sq_sum = 0.0
    total_pixels = 0
    total_samples = 0
    rows: List[dict] = []

    for b_idx, (b_u8, tx_rc, g_u8, s_idx, map_id, tx_i) in enumerate(loader):
        if max_batches and b_idx >= max_batches:
            break
        x_in, target = assemble_batch_on_device(
            b_u8, tx_rc, g_u8, spec.preprocess, spec.channels, buggy_dist_t, ys_t, xs_t, device
        )
        pred = model(x_in)
        diff = pred - target
        sq = diff.square()
        ab = diff.abs()
        csq = (pred.clamp(0.0, 1.0) - target).square()

        sq_sum += float(sq.sum().item())
        abs_sum += float(ab.sum().item())
        clamped_sq_sum += float(csq.sum().item())
        total_pixels += int(target.numel())
        total_samples += int(target.shape[0])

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

    summary = {
        "samples": total_samples,
        "pixels": total_pixels,
        "mse_normalized": sq_sum / max(total_pixels, 1),
        "rmse_db": math.sqrt(sq_sum / max(total_pixels, 1)) * DB_RANGE,
        "mae_db": (abs_sum / max(total_pixels, 1)) * DB_RANGE,
        "rmse_db_clamped": math.sqrt(clamped_sq_sum / max(total_pixels, 1)) * DB_RANGE,
    }
    return summary, rows


def is_run_complete(run_dir: Path, expected_epochs: int) -> bool:
    req = ("manifest.json", "metrics.json", "history.csv", "test_per_sample.csv", "best.pt", "last.pt")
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
    epochs: int = 50,
    workers: int = 2,
    smoke: bool = False,
) -> None:
    run_dir = output_root / spec.rel_dir
    if not smoke and is_run_complete(run_dir, epochs):
        m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        print(f"[SKIP COMPLETE] {spec.rel_dir} | best_ep={m['best_epoch']} val={m['val']['rmse_db']:.4f} test={m['test']['rmse_db']:.4f} dB")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    set_reproducibility(spec.seed)
    model = build_model_verified(spec.arch).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=1e-4, weight_decay=0.0)

    buggy_dist_t = torch.from_numpy(cache.buggy_distance).to(device)
    ys_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, IMAGE_SIZE, 1)
    xs_t = torch.arange(IMAGE_SIZE, device=device, dtype=torch.float64).view(1, 1, IMAGE_SIZE)

    train_ds = CachedRadioMapDataset(cache, splits["train"])
    val_ds = CachedRadioMapDataset(cache, splits["val"])
    test_ds = CachedRadioMapDataset(cache, splits["test"])

    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=workers, pin_memory=True)

    if smoke:
        # 3 train steps + 2 val batches to prove end-to-end correctness & measure real H100 speed
        gen = torch.Generator().manual_seed(spec.seed)
        tr_loader = DataLoader(train_ds, batch_size=15, shuffle=True, drop_last=True, num_workers=0, generator=gen)
        model.train()
        t0 = time.time()
        for step, (b_u8, tx_rc, g_u8, _, _, _) in enumerate(tr_loader):
            if step >= 5:
                break
            x_in, target = assemble_batch_on_device(
                b_u8, tx_rc, g_u8, spec.preprocess, spec.channels, buggy_dist_t, ys_t, xs_t, device
            )
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_in)
            loss = F.mse_loss(pred, target)
            loss.backward()
            gnorm = float(torch.sqrt(sum(p.grad.square().sum() for p in trainable if p.grad is not None)).item())
            assert math.isfinite(float(loss.item())) and gnorm > 0.0, f"Invalid loss/grad in smoke: {loss.item()}, {gnorm}"
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        val_m, _ = evaluate_loader(model, val_loader, spec, buggy_dist_t, ys_t, xs_t, device, max_batches=2)
        print(
            f"[SMOKE PASS] {spec.rel_dir} | 5 steps in {dt:.2f}s | "
            f"last_mse={loss.item():.5f} grad_norm={gnorm:.4f} val2_rmse={val_m['rmse_db']:.3f} dB"
        )
        del model, optimizer
        torch.cuda.empty_cache()
        return

    # Save manifest
    manifest = {
        "schema": "access-h100-v1",
        "run_spec": {
            "group": spec.group,
            "arch": spec.arch,
            "preprocess": spec.preprocess,
            "channels": spec.channels,
            "seed": spec.seed,
            "rel_dir": spec.rel_dir,
        },
        "training": {
            "epochs": epochs,
            "optimizer": "Adam",
            "lr": 1e-4,
            "weight_decay": 0.0,
            "batch_size": 15,
            "eval_batch_size": 16,
            "drop_last": True,
            "amp": False,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic": True,
            "split_mode": "legacy",
            "split_sha256": EXPECTED_SPLIT_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_ast_sha256": EXPECTED_UPSTREAM_AST_SHA256,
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

    # Auto-resume from last.pt if interrupted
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
        print(f"[RESUME] {spec.rel_dir} from epoch {start_epoch} (best={best_val_rmse:.4f}@{best_epoch})")
    else:
        print(f"[START]  {spec.rel_dir} (arch={spec.arch}, prep={spec.preprocess}, seed={spec.seed})")

    t_start_run = time.time()
    history_fields = [
        "epoch", "lr", "train_mse", "train_samples", "val_rmse_db", "val_mae_db",
        "val_mse_normalized", "epoch_seconds",
    ]

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time()
        # Deterministic per-epoch shuffle matching train_controlled.py convention
        gen = torch.Generator().manual_seed(spec.seed * 1000 + epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=15,
            shuffle=True,
            drop_last=True,
            num_workers=workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=gen,
        )

        model.train()
        tr_sq_sum = 0.0
        tr_samples = 0
        for b_u8, tx_rc, g_u8, _, _, _ in train_loader:
            x_in, target = assemble_batch_on_device(
                b_u8, tx_rc, g_u8, spec.preprocess, spec.channels, buggy_dist_t, ys_t, xs_t, device
            )
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_in)
            loss = F.mse_loss(pred, target)
            loss.backward()
            optimizer.step()
            bs = int(target.shape[0])
            tr_sq_sum += float(loss.item()) * bs
            tr_samples += bs

        train_mse = tr_sq_sum / max(tr_samples, 1)
        val_m, _ = evaluate_loader(model, val_loader, spec, buggy_dist_t, ys_t, xs_t, device)
        ep_sec = time.time() - t_ep

        is_best = val_m["rmse_db"] < best_val_rmse
        if is_best:
            best_val_rmse = val_m["rmse_db"]
            best_epoch = epoch

        state_payload = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_rmse": best_val_rmse,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "run_spec": manifest["run_spec"],
        }
        if is_best:
            atomic_torch_save(best_ckpt_path, state_payload)
        atomic_torch_save(last_ckpt_path, state_payload)

        row = {
            "epoch": epoch,
            "lr": 1e-4,
            "train_mse": train_mse,
            "train_samples": tr_samples,
            "val_rmse_db": val_m["rmse_db"],
            "val_mae_db": val_m["mae_db"],
            "val_mse_normalized": val_m["mse_normalized"],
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
        msg = (
            f"[{ts}] {spec.rel_dir} ep={epoch:02d}/{epochs} "
            f"train_mse={train_mse:.6f} val_rmse={val_m['rmse_db']:.4f} "
            f"best={best_val_rmse:.4f}@{best_epoch} ({ep_sec:.1f}s)"
        )
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    # Final evaluation on best checkpoint (exact val & full 7,920 test)
    best_ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)
    val_best_m, _ = evaluate_loader(model, val_loader, spec, buggy_dist_t, ys_t, xs_t, device)
    test_best_m, test_rows = evaluate_loader(
        model, test_loader, spec, buggy_dist_t, ys_t, xs_t, device, collect_per_sample=True
    )

    # Write per-sample test CSV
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
    done_msg = (
        f"[COMPLETE] {spec.rel_dir} | best_ep={best_epoch} "
        f"val_rmse={val_best_m['rmse_db']:.4f} test_rmse={test_best_m['rmse_db']:.4f} "
        f"test_mae={test_best_m['mae_db']:.4f} dB"
    )
    print(done_msg, flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(done_msg + "\n")

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def aggregate_completed(output_root: Path) -> None:
    """Write live summary CSVs for all completed H100 runs."""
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
    with (sum_dir / "h100_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    grouped: Dict[Tuple[str, str, str, int], List[dict]] = {}
    for r in rows:
        key = (r["group"], r["arch"], r["preprocess"], r["channels"])
        grouped.setdefault(key, []).append(r)
    sum_rows = []
    for (grp, arch, prep, ch), items in grouped.items():
        rmses = [x["test_rmse_db"] for x in items]
        maes = [x["test_mae_db"] for x in items]
        vals = [x["val_rmse_db"] for x in items]
        n = len(items)
        sum_rows.append({
            "group": grp,
            "arch": arch,
            "preprocess": prep,
            "channels": ch,
            "n": n,
            "val_rmse_mean": float(np.mean(vals)),
            "val_rmse_std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
            "test_rmse_mean": float(np.mean(rmses)),
            "test_rmse_std": float(np.std(rmses, ddof=1)) if n > 1 else 0.0,
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_std": float(np.std(maes, ddof=1)) if n > 1 else 0.0,
        })
    with (sum_dir / "h100_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    print(f"[SUMMARY] Updated {sum_dir / 'h100_summary.csv'} ({len(rows)}/16 runs complete).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab H100 Golden Full Pack trainer.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to RadioMapSeer directory on local SSD.")
    parser.add_argument("--output-root", type=Path, required=True, help="Persistent output dir (e.g., on Google Drive).")
    parser.add_argument("--queue", choices=("all", "calib", "m1_pe", "m3_radiounet_byte", "m2_cnn"), default="all")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Run 5-step smoke verification across selected queue.")
    parser.add_argument("--status", action="store_true", help="Print queue completion status without loading data.")
    args = parser.parse_args()

    queue = build_queue(args.queue)
    if args.status:
        done = 0
        for sp in queue:
            ok = is_run_complete(args.output_root / sp.rel_dir, args.epochs)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch={torch.__version__}")
    splits = get_legacy_splits()

    # In smoke mode, only cache 20 maps (~100 MB, 2 seconds) so smoke test finishes in <15s
    if args.smoke:
        smoke_splits = {
            "train": splits["train"][:10],
            "val": splits["val"][:5],
            "test": splits["test"][:5],
        }
        load_mids = smoke_splits["train"] + smoke_splits["val"] + smoke_splits["test"]
        cache = RadioMapRAMCache(args.data_root, map_ids_to_load=load_mids)
        cache.verify_pixel_exactness()
        # Smoke-test 1 representative seed per unique (group, arch, preprocess)
        seen = set()
        for sp in queue:
            key = (sp.group, sp.arch, sp.preprocess)
            if key in seen:
                continue
            seen.add(key)
            run_single_experiment(sp, cache, smoke_splits, args.output_root, device, epochs=args.epochs, workers=0, smoke=True)
        print("[SMOKE ALL PASSED] Ready for full H100 run!")
        return

    cache = RadioMapRAMCache(args.data_root)
    cache.verify_pixel_exactness()
    for sp in queue:
        run_single_experiment(sp, cache, splits, args.output_root, device, epochs=args.epochs, workers=args.workers, smoke=False)
        aggregate_completed(args.output_root)


if __name__ == "__main__":
    main()
