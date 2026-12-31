"""Shared data, model, loss, and reproducibility utilities for paper experiments."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
try:
    from skimage import io
except ImportError:  # pragma: no cover - Pillow fallback when scikit-image is absent
    from PIL import Image as _PILImage

    class _PilIoFallback:
        @staticmethod
        def imread(path):
            with _PILImage.open(path) as img:
                return np.asarray(img)

    io = _PilIoFallback()
from torch.utils.data import Dataset


DB_RANGE = 80.0
IMAGE_SIZE = 256
DISTANCE_SCALE = 362.0
TARGET_THRESHOLD = 0.2
NUM_MAPS = 700
NUM_TX = 80
MAP_SHUFFLE_SEED = 42


@dataclass(frozen=True)
class PreprocessSpec:
    name: str
    channel_scale: str
    distance_mode: str


PREPROCESS_SPECS: Dict[str, PreprocessSpec] = {
    "byte_buggy": PreprocessSpec("byte_buggy", "byte", "buggy"),
    "byte_correct": PreprocessSpec("byte_correct", "byte", "correct"),
    "unit_buggy": PreprocessSpec("unit_buggy", "unit", "buggy"),
    "unit_correct": PreprocessSpec("unit_correct", "unit", "correct"),
    "unit_zero": PreprocessSpec("unit_zero", "unit", "zero"),
}


def parse_csv_ints(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_csv_floats(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_csv_strings(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def stable_float_tag(value: float) -> str:
    return f"{value:.10g}".replace("-", "m").replace(".", "p")


def shuffled_map_ids(seed: int = MAP_SHUFFLE_SEED) -> np.ndarray:
    map_ids = np.arange(1, NUM_MAPS + 1, dtype=np.int16)
    rng = np.random.RandomState(seed)
    rng.shuffle(map_ids)
    return map_ids


def split_map_ids(split_mode: str, phase: str) -> np.ndarray:
    map_ids = shuffled_map_ids()
    if split_mode == "legacy":
        slices = {
            "train": slice(0, 501),
            "val": slice(501, 601),
            "test": slice(601, 700),
        }
    elif split_mode == "balanced":
        slices = {
            "train": slice(0, 500),
            "val": slice(500, 600),
            "test": slice(600, 700),
        }
    else:
        raise ValueError(f"Unknown split mode: {split_mode}")
    if phase not in slices:
        raise ValueError(f"Unknown phase: {phase}")
    return map_ids[slices[phase]].copy()


def _read_grayscale(path: Path) -> np.ndarray:
    array = np.asarray(io.imread(str(path)))
    if array.ndim != 2:
        raise ValueError(f"Expected a grayscale image, got shape {array.shape}: {path}")
    return array


class ControlledRadioMapDataset(Dataset):
    """Minimal RadioMapSeer DPM loader with explicit preprocessing factors."""

    def __init__(
        self,
        data_root: Path,
        phase: str,
        preprocess: str,
        split_mode: str = "legacy",
        num_tx: int = NUM_TX,
        target_threshold: float = TARGET_THRESHOLD,
    ) -> None:
        if preprocess not in PREPROCESS_SPECS:
            known = ", ".join(sorted(PREPROCESS_SPECS))
            raise ValueError(f"Unknown preprocessing config '{preprocess}'. Known: {known}")
        self.data_root = Path(data_root).resolve()
        self.phase = phase
        self.spec = PREPROCESS_SPECS[preprocess]
        self.split_mode = split_mode
        self.map_ids = split_map_ids(split_mode, phase)
        self.num_tx = int(num_tx)
        self.target_threshold = float(target_threshold)
        self.building_dir = self.data_root / "png" / "buildings_complete"
        self.tx_dir = self.data_root / "png" / "antennas"
        self.gain_dir = self.data_root / "gain" / "DPM"
        self._buggy_distance = (
            distance_transform_edt(np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8))
            / DISTANCE_SCALE
        ).astype(np.float32)
        self._validate_layout()

    def _validate_layout(self) -> None:
        for directory in (self.building_dir, self.tx_dir, self.gain_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"RadioMapSeer directory not found: {directory}")
        map_id = int(self.map_ids[0])
        required = (
            self.building_dir / f"{map_id}.png",
            self.tx_dir / f"{map_id}_0.png",
            self.gain_dir / f"{map_id}_0.png",
        )
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"RadioMapSeer sample not found: {path}")

    def __len__(self) -> int:
        return len(self.map_ids) * self.num_tx

    def sample_metadata(self, index: int) -> Tuple[int, int]:
        map_offset, tx_index = divmod(int(index), self.num_tx)
        return int(self.map_ids[map_offset]), int(tx_index)

    def _distance_channel(self, tx: np.ndarray) -> np.ndarray:
        if self.spec.distance_mode == "buggy":
            return self._buggy_distance.copy()
        if self.spec.distance_mode == "correct":
            return (distance_transform_edt(tx == 0) / DISTANCE_SCALE).astype(np.float32)
        if self.spec.distance_mode == "zero":
            return np.zeros_like(tx, dtype=np.float32)
        raise RuntimeError(f"Unsupported distance mode: {self.spec.distance_mode}")

    def __getitem__(self, index: int):
        map_id, tx_index = self.sample_metadata(index)
        building = _read_grayscale(self.building_dir / f"{map_id}.png").astype(
            np.float32, copy=True
        )
        tx = _read_grayscale(self.tx_dir / f"{map_id}_{tx_index}.png").astype(
            np.float32, copy=True
        )
        gain = _read_grayscale(self.gain_dir / f"{map_id}_{tx_index}.png").astype(
            np.float32, copy=True
        )

        distance = self._distance_channel(tx)
        if self.spec.channel_scale == "unit":
            building /= 255.0
            tx /= 255.0
        elif self.spec.channel_scale != "byte":
            raise RuntimeError(f"Unsupported channel scale: {self.spec.channel_scale}")

        target = gain / 255.0
        if self.target_threshold > 0:
            target = np.maximum(target, self.target_threshold)
            target = (target - self.target_threshold) / (1.0 - self.target_threshold)

        inputs = np.stack((building, tx, distance), axis=0).astype(np.float32, copy=False)
        target = target[None, :, :].astype(np.float32, copy=False)
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(target),
            int(index),
            map_id,
            tx_index,
        )


def conv_relu(
    in_channels: int,
    out_channels: int,
    kernel: int,
    padding: int,
    pool: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool, stride=pool),
    )


def conv_relu_transpose(
    in_channels: int,
    out_channels: int,
    kernel: int,
    padding: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(
            in_channels, out_channels, kernel, stride=2, padding=padding
        ),
        nn.ReLU(inplace=True),
    )


class TransformerBottleneck(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        flat = x.flatten(2).transpose(1, 2)
        normalized = self.norm1(flat)
        attended, _ = self.attention(normalized, normalized, normalized)
        flat = flat + attended
        flat = flat + self.mlp(self.norm2(flat))
        return flat.transpose(1, 2).reshape(batch, channels, height, width)


class HybridRadioUNet(nn.Module):
    """Shallow 4-stage convolutional U-Net with a 16x16 Transformer bottleneck."""

    def __init__(self, inputs: int = 3, output_sigmoid: bool = False) -> None:
        super().__init__()
        self.output_sigmoid = bool(output_sigmoid)
        self.layer0 = conv_relu(inputs, 64, kernel=3, padding=1, pool=2)
        self.layer1 = conv_relu(64, 128, kernel=3, padding=1, pool=2)
        self.layer2 = conv_relu(128, 256, kernel=3, padding=1, pool=2)
        self.layer3 = conv_relu(256, 512, kernel=3, padding=1, pool=2)
        self.transformer = TransformerBottleneck(dim=512, num_heads=8)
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
        output = self.final_conv(u0)
        return torch.sigmoid(output) if self.output_sigmoid else output


def _aligned_gradients(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    grad_x = tensor[:, :, :, :-1] - tensor[:, :, :, 1:]
    grad_y = tensor[:, :, :-1, :] - tensor[:, :, 1:, :]
    return grad_x[:, :, :-1, :], grad_y[:, :, :, :-1]


class RegularizedMSE(nn.Module):
    """MSE plus an explicitly named and separately reported regularizer."""

    VALID_KINDS = ("none", "isotropic", "radial_raw", "radial_unit_outdoor")

    def __init__(self, kind: str = "none", weight: float = 0.0) -> None:
        super().__init__()
        if kind not in self.VALID_KINDS:
            raise ValueError(f"Unknown regularizer '{kind}'. Known: {self.VALID_KINDS}")
        self.kind = kind
        self.weight = float(weight)

    def regularizer(self, pred: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        if self.kind == "none":
            return pred.new_zeros(())

        buildings = inputs[:, 0:1]
        grad_p_x, grad_p_y = _aligned_gradients(pred)
        grad_b_x, grad_b_y = _aligned_gradients(buildings)
        boundary_weight = torch.exp(
            -10.0 * torch.sqrt(grad_b_x.square() + grad_b_y.square() + 1e-8)
        )

        if self.kind == "isotropic":
            return torch.mean(boundary_weight * (grad_p_x.square() + grad_p_y.square()))

        distance = inputs[:, 2:3]
        grad_d_x, grad_d_y = _aligned_gradients(distance)
        if self.kind == "radial_raw":
            directional = grad_p_x * grad_d_x + grad_p_y * grad_d_y
            return torch.mean(boundary_weight * F.relu(directional))

        grad_d_norm = torch.sqrt(grad_d_x.square() + grad_d_y.square()).clamp_min(1e-8)
        unit_d_x = grad_d_x / grad_d_norm
        unit_d_y = grad_d_y / grad_d_norm
        directional = grad_p_x * unit_d_x + grad_p_y * unit_d_y
        outdoor = (buildings[:, :, :-1, :-1] < 0.5).to(pred.dtype)
        valid_weight = boundary_weight * outdoor
        numerator = torch.sum(valid_weight * F.relu(directional))
        denominator = valid_weight.sum().clamp_min(1.0)
        return numerator / denominator

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mse = F.mse_loss(pred, target)
        reg = self.regularizer(pred, inputs)
        return mse + self.weight * reg, mse, reg


def set_reproducibility(seed: int, allow_nondeterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    if not allow_nondeterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = bool(allow_nondeterministic)
    torch.backends.cudnn.deterministic = not allow_nondeterministic
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(
            not allow_nondeterministic, warn_only=True
        )


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def amp_autocast(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_metadata() -> Dict[str, object]:
    gpu_names: List[str] = []
    if torch.cuda.is_available():
        gpu_names = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_names": gpu_names,
    }


def atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=True)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def load_torch_file(path: Path, device: torch.device, weights_only: bool = False):
    """Load trusted local artifacts across pre- and post-PyTorch-2.6 APIs."""
    try:
        return torch.load(
            str(path), map_location=device, weights_only=weights_only
        )
    except TypeError:
        return torch.load(str(path), map_location=device)


def load_state_dict_file(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    payload = load_torch_file(path, device, weights_only=False)
    if isinstance(payload, dict) and "model_state" in payload:
        return payload["model_state"]
    return payload
