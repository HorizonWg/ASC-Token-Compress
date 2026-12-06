"""Integrate-and-Trigger Pruning (ITP) — the patch-selection rule inside ASC-ViT.

Each spatial-merge unit carries an accumulator that integrates its per-transition RGB-L1
change over time and fires when it crosses a threshold, reminiscent of integrate-and-fire
spiking dynamics:

    a_t = alpha * a_{t-1} + delta_t          integrate (EMA, decay alpha)
    fire when a_t >= theta                   trigger  -> the patch is kept
    a_t <- a_t - theta   on firing           soft reset
    a_t <- 0             on an anchor frame  hard reset (anchors are kept in full)

``theta`` is found by bisection so the retained fraction matches the target keep ratio
rho = 1 - prune_rate. ``delta_t`` is optionally debiased by its per-frame spatial mean to
cancel global brightness flicker.

Pure tensor logic; no torch.nn dependency.
"""

from __future__ import annotations

import torch

from asc.logging_utils import get_logger

log = get_logger("models._asc_itp")


def _derive_anchor_t(T: int, asc_anchor_interval: int, device: torch.device) -> torch.Tensor:
    """Fixed-cadence anchor_t: t=0 always an anchor, plus every asc_anchor_interval-th
    chunk when interval > 0. Shared by both single- and multi-video paths."""
    a = torch.zeros(T, dtype=torch.bool, device=device)
    a[0] = True
    if asc_anchor_interval > 0:
        a |= (torch.arange(T, device=device) % asc_anchor_interval == 0)
    return a


def _trigger_loop(
    deltas: torch.Tensor,        # (T-1, Hm, Wm), float (already debiased if requested)
    anchor_t: torch.Tensor,      # (T,), bool — t=0 forced True
    d: float,
    alpha: float,
    *,
    return_mask: bool,
) -> tuple[int, torch.Tensor | None]:
    """EMA + soft-reset accumulator at threshold d. Sync count once at end."""
    T = anchor_t.shape[0]
    Hm, Wm = deltas.shape[1], deltas.shape[2]
    device = deltas.device

    anchor_list = anchor_t.detach().to("cpu").tolist()

    acc = torch.zeros(Hm, Wm, dtype=deltas.dtype, device=device)
    keep = None
    if return_mask:
        keep = torch.zeros(T, Hm, Wm, dtype=torch.bool, device=device)
        keep[0] = True
    n_anchor = 1  # tubelet 0
    count_trig = torch.zeros((), dtype=torch.long, device=device)

    zeros = torch.zeros_like(acc)
    for t in range(1, T):
        acc = alpha * acc + deltas[t - 1]
        if anchor_list[t]:
            if return_mask:
                keep[t] = True
            n_anchor += 1
            acc = zeros.clone()
        else:
            trig = acc >= d
            if return_mask:
                keep[t] = trig
            count_trig = count_trig + trig.sum()
            acc = torch.where(trig, acc - d, acc)
    count = int(count_trig.item()) + n_anchor * Hm * Wm
    return count, keep


def compute_content_val(
    pixel_values_videos: torch.Tensor,
    video_size_thw: tuple[int, int, int],
    spatial_merge_size: int,
) -> torch.Tensor:
    """Per-transition RGB-L1 content value (pre-debias), shape (T-1,).

    content_val[i] = mean over merge-units of sum_channels |px[i+1] - px[i]|.
    This is the PySceneDetect ContentDetector analog on raw RGB.
    """
    T, H, W = (int(x) for x in video_size_thw)
    merge = spatial_merge_size
    Hm, Wm = H // merge, W // merge
    if T <= 1:
        return torch.zeros(0, dtype=torch.float32, device=pixel_values_videos.device)

    content = pixel_values_videos.shape[-1]
    pv = pixel_values_videos.reshape(T, Hm, Wm, merge, merge, content)
    pv = pv.permute(0, 1, 3, 2, 4, 5).contiguous()
    px = pv.reshape(T, H, W, content)
    px = px.reshape(T, Hm, merge, Wm, merge, content)
    px = px.permute(0, 1, 3, 2, 4, 5).contiguous()
    px = px.reshape(T, Hm, Wm, -1).float()

    deltas = (px[1:] - px[:-1]).abs().sum(dim=-1)  # (T-1, Hm, Wm)
    return deltas.mean(dim=(1, 2))                 # (T-1,)


def itp_retention_mask(
    pixel_values_videos: torch.Tensor,
    video_size_thw: tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
    *,
    alpha: float,
    debias: bool,
    asc_anchor_interval: int,
    max_iter: int = 8,
    tol: float = 0.02,
    anchor_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Single-video ITP mask. Returns (mask, bisect_iters_used, anchor_t_used)."""
    T, H, W = (int(x) for x in video_size_thw)
    merge = spatial_merge_size
    Hm, Wm = H // merge, W // merge
    N = T * Hm * Wm
    device = pixel_values_videos.device

    if anchor_t is not None:
        assert anchor_t.shape[0] == T, (
            f"anchor_t length {anchor_t.shape[0]} != T {T}"
        )
        at = anchor_t.to(device=device, dtype=torch.bool)
    else:
        at = _derive_anchor_t(T, asc_anchor_interval, device)

    if T <= 1 or q <= 0:
        return torch.ones(N, dtype=torch.bool, device=device), 0, at

    content = pixel_values_videos.shape[-1]
    pv = pixel_values_videos.reshape(T, Hm, Wm, merge, merge, content)
    pv = pv.permute(0, 1, 3, 2, 4, 5).contiguous()
    px = pv.reshape(T, H, W, content)
    px = px.reshape(T, Hm, merge, Wm, merge, content)
    px = px.permute(0, 1, 3, 2, 4, 5).contiguous()
    px = px.reshape(T, Hm, Wm, -1).float()

    deltas = (px[1:] - px[:-1]).abs().sum(dim=-1)  # (T-1, Hm, Wm)

    if debias:
        deltas = (deltas - deltas.mean(dim=(1, 2), keepdim=True)).clamp_min_(0.0)

    F_tubelets = int(at.sum().item())
    F_tokens = F_tubelets * Hm * Wm
    target = int(round((1.0 - q) * N))

    if target <= F_tokens:
        eff_q = 1.0 - F_tokens / N
        log.warning(
            "ITP: forced-kept (%d) >= target (%d); keeping only forced. "
            "Effective prune rate = %.3f (< requested %.3f). "
            "Decrease anchor density or lower q.",
            F_tokens, target, eff_q, q,
        )
        mask = at.view(T, 1, 1).expand(T, Hm, Wm).clone()
        return mask.reshape(-1).contiguous(), 0, at
    if target >= N:
        log.warning("ITP: target (%d) >= N (%d); keeping all.", target, N)
        return torch.ones(N, dtype=torch.bool, device=device), 0, at

    L_total = float(deltas.sum().item())
    target_triggered = target - F_tokens
    d_init = L_total / max(1, target_triggered)
    d_max_step = float(deltas.max().item())

    lo, hi = 0.0, max(d_init * 4.0, d_max_step * float(T))
    d = d_init

    best_d = d
    best_diff = None
    iters_used = 0
    for _ in range(max_iter):
        iters_used += 1
        count, _ = _trigger_loop(deltas, at, d, alpha, return_mask=False)
        diff = abs(count - target)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_d = d
        if diff <= tol * target:
            break
        if count > target:
            lo = d
        else:
            hi = d
        d = 0.5 * (lo + hi)

    _, mask = _trigger_loop(deltas, at, best_d, alpha, return_mask=True)
    return mask.reshape(-1).contiguous(), iters_used, at


def itp_compute_keep_mask(
    pixel_values_videos: torch.Tensor,
    video_grid_thw: torch.Tensor,
    q: float,
    spatial_merge_size: int = 2,
    *,
    alpha: float,
    debias: bool,
    asc_anchor_interval: int,
    max_iter: int = 8,
    tol: float = 0.02,
    anchor_t_list: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int, list[torch.Tensor]]:
    """Multi-video iterator. Returns (flat keep mask, max_bisect_iters, anchor_t_list_used)."""
    device = pixel_values_videos.device

    if q <= 0:
        total = sum(
            int(t) * (int(h) // spatial_merge_size) * (int(w) // spatial_merge_size)
            for t, h, w in video_grid_thw.tolist()
        )
        used: list[torch.Tensor] = []
        for i, (t, h, w) in enumerate(video_grid_thw.tolist()):
            T = int(t)
            if anchor_t_list is not None:
                a_in = anchor_t_list[i]
                assert a_in.shape[0] == T, (
                    f"anchor_t_list[{i}] length {a_in.shape[0]} != T {T}"
                )
                used.append(a_in.to(device=device, dtype=torch.bool))
            else:
                used.append(_derive_anchor_t(T, asc_anchor_interval, device))
        return torch.ones(total, dtype=torch.bool, device=device), 0, used

    px_offset = 0
    parts: list[torch.Tensor] = []
    used = []
    max_iters = 0
    for i, (T, H, W) in enumerate(video_grid_thw.tolist()):
        T, H, W = int(T), int(H), int(W)
        n_patches = T * H * W
        vid_px = pixel_values_videos[px_offset: px_offset + n_patches]
        at_in = anchor_t_list[i] if anchor_t_list is not None else None
        m, iters, at_used = itp_retention_mask(
            vid_px, (T, H, W), spatial_merge_size, q,
            alpha=alpha, debias=debias,
            asc_anchor_interval=asc_anchor_interval, max_iter=max_iter, tol=tol,
            anchor_t=at_in,
        )
        parts.append(m)
        used.append(at_used)
        max_iters = max(max_iters, iters)
        px_offset += n_patches

    if not parts:
        return torch.ones(0, dtype=torch.bool, device=device), 0, []
    return torch.cat(parts, dim=0), max_iters, used