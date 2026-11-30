"""Exact vectorized 2D ray-casting LOS/NLOS and spatial geometry helpers for RadioMapSeer."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


@torch.no_grad()
def compute_los_masks_for_map(
    building_u8: np.ndarray,
    tx_coords: np.ndarray,
    device: torch.device,
    num_steps: int = 512,
    tx_chunk: int = 8,
    step_chunk: int = 64,
) -> np.ndarray:
    """Compute exact 2D geometric LOS masks for all Tx on a single 256x256 building map.

    Args:
        building_u8: (H, W) uint8 array, >127 denotes building interior.
        tx_coords: (N, 2) int array of (row, col) transmitter coordinates.
        device: torch device (CUDA strongly recommended).
        num_steps: ray marching samples along (0, 1); 512 guarantees <= 0.71 px step on 256x256.

    Returns:
        los_bool: (N, H, W) bool numpy array. True iff pixel is outdoor (not building) AND
                  no strictly intermediate pixel along the straight segment from Tx to pixel
                  intersects a building.
    """
    H, W = building_u8.shape
    b_bool = torch.from_numpy(building_u8 > 127).to(device)  # (H, W)
    outdoor = ~b_bool  # (H, W)

    yy = torch.arange(H, device=device, dtype=torch.float32)[:, None]  # (H, 1)
    xx = torch.arange(W, device=device, dtype=torch.float32)[None, :]  # (1, W)
    # t strictly in (0, 1)
    ts = torch.linspace(1.0 / num_steps, 1.0 - 1.0 / num_steps, num_steps - 1, device=device, dtype=torch.float32)

    N = len(tx_coords)
    out = np.zeros((N, H, W), dtype=bool)
    tx_t = torch.from_numpy(tx_coords.astype(np.float32)).to(device)  # (N, 2)

    for start in range(0, N, tx_chunk):
        end = min(start + tx_chunk, N)
        r0 = tx_t[start:end, 0].view(-1, 1, 1, 1)  # (B, 1, 1, 1)
        c0 = tx_t[start:end, 1].view(-1, 1, 1, 1)
        r0_i = r0.long().squeeze(1)  # (B, 1, 1)
        c0_i = c0.long().squeeze(1)

        dr = yy.view(1, 1, H, 1) - r0  # (B, 1, H, 1) -> broadcast with xx
        dc = xx.view(1, 1, 1, W) - c0  # (B, 1, 1, W)

        blocked = torch.zeros((end - start, H, W), dtype=torch.bool, device=device)
        yy_grid = yy.long().view(1, 1, H, 1)
        xx_grid = xx.long().view(1, 1, 1, W)
        for s0 in range(0, len(ts), step_chunk):
            t_seg = ts[s0:s0 + step_chunk].view(1, -1, 1, 1)  # (1, S, 1, 1)
            rr = torch.round(r0 + t_seg * dr).long().clamp_(0, H - 1)  # (B, S, H, 1)
            cc = torch.round(c0 + t_seg * dc).long().clamp_(0, W - 1)  # (B, S, 1, W)
            rr_full = rr.expand(-1, -1, H, W)
            cc_full = cc.expand(-1, -1, H, W)

            # Exclude the Tx pixel itself and the target endpoint pixel
            is_tx = (rr_full == r0_i.unsqueeze(1)) & (cc_full == c0_i.unsqueeze(1))
            is_end = (rr_full == yy_grid) & (cc_full == xx_grid)
            hit = b_bool[rr_full, cc_full] & (~is_tx) & (~is_end)
            blocked |= hit.any(dim=1)

        los = outdoor.unsqueeze(0) & (~blocked)
        out[start:end] = los.cpu().numpy()

    return out


def compute_building_distance_px(building_u8: np.ndarray) -> np.ndarray:
    """Euclidean distance in pixels from each outdoor pixel to the nearest building pixel."""
    return distance_transform_edt(building_u8 <= 127).astype(np.float32)


def extract_tx_coord(tx_u8: np.ndarray) -> tuple[int, int]:
    """Return (row, col) of the single transmitter pixel in a RadioMapSeer antenna PNG."""
    nz = np.argwhere(tx_u8 > 0)
    if len(nz) != 1:
        raise ValueError(f"Expected exactly 1 Tx pixel, found {len(nz)}")
    return int(nz[0, 0]), int(nz[0, 1])


def verify_raycaster_vs_bresenham(building_u8: np.ndarray, r0: int, c0: int, device: torch.device) -> float:
    """Sanity-check GPU ray-caster against integer Bresenham stepping on 500 random outdoor pixels."""
    los_gpu = compute_los_masks_for_map(building_u8, np.array([[r0, c0]], dtype=np.int32), device)[0]
    b_mask = building_u8 > 127
    outdoor_pts = np.argwhere(~b_mask)
    rng = np.random.RandomState(42)
    chosen = outdoor_pts[rng.choice(len(outdoor_pts), size=min(500, len(outdoor_pts)), replace=False)]

    agree = 0
    for r1, c1 in chosen:
        # Exact Bresenham line between (r0, c0) and (r1, c1)
        x0, y0, x1, y1 = int(c0), int(r0), int(c1), int(r1)
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        cx, cy = x0, y0
        blocked = False
        while True:
            if (cy != r0 or cx != c0) and (cy != r1 or cx != c1):
                if b_mask[cy, cx]:
                    blocked = True
                    break
            if cx == x1 and cy == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                cx += sx
            if e2 < dx:
                err += dx
                cy += sy
        if bool(los_gpu[r1, c1]) == (not blocked):
            agree += 1
    return agree / len(chosen)
