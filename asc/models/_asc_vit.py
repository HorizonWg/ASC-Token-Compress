"""ASC-ViT position-preserving assembly + frame-embedding loader (Qwen2.5-Omni).

After ITP selects which patches survive, the kept patches are concatenated into a single
sparse sequence and the ViT's positional bookkeeping is gathered at the kept indices, so
each patch keeps the position it had in the original grid. This module builds that
bookkeeping — `position_ids`, `cu_seqlens`, `cu_window_seqlens`, `window_index` — for one
or more videos, widening the windowed and full-attention scopes from per-tubelet (stock
Qwen2.5-Omni) to per-anchor-segment, which is what makes attention segment-wide.

It also loads the learnable per-temporal-chunk frame embeddings, the only parameters
ASC-ViT adds on top of the base model.

Pure tensor logic; CPU-runnable; no torch.nn dependency.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from asc.logging_utils import get_logger

log = get_logger("models._asc_vit")

_CKPT_FE_KEY = "thinker.visual.frame_embeddings.weight"


def load_frame_embeddings_weight(model_path: str) -> torch.Tensor:
    """Load frame_embeddings weight with a two-source fallback strategy.

    1. Try to read ``thinker.visual.frame_embeddings.weight`` from the full
       model checkpoint (sharded or single-file ``model.safetensors``).
    2. If ``frame_embeddings.safetensors`` exists at *model_path*, it
       **unconditionally overrides** whatever was (or was not) loaded in step 1.
    3. If neither source provides the weight, raise ``FileNotFoundError``.

    Uses ``safetensors.safe_open`` + ``get_tensor`` to read a single tensor
    without loading the entire shard into memory.
    """
    weight: torch.Tensor | None = None
    model_dir = Path(model_path)

    # --- Step 1: full checkpoint (sharded or single) ---
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"

    if index_path.exists():
        try:
            index = json.loads(index_path.read_text())
            shard_name = index.get("weight_map", {}).get(_CKPT_FE_KEY)
            if shard_name is not None:
                shard_path = model_dir / shard_name
                if shard_path.exists():
                    from safetensors import safe_open
                    with safe_open(str(shard_path), framework="pt") as f:
                        weight = f.get_tensor(_CKPT_FE_KEY)
                    log.debug("Loaded frame_embeddings from full checkpoint shard %s", shard_name)
        except Exception as exc:
            log.warning("Failed to read frame_embeddings from sharded checkpoint: %s", exc)

    elif single_path.exists():
        try:
            from safetensors import safe_open
            with safe_open(str(single_path), framework="pt") as f:
                if _CKPT_FE_KEY in f.keys():
                    weight = f.get_tensor(_CKPT_FE_KEY)
                    log.debug("Loaded frame_embeddings from single model.safetensors")
        except Exception as exc:
            log.warning("Failed to read frame_embeddings from model.safetensors: %s", exc)

    # --- Step 2: standalone file overrides unconditionally ---
    standalone_path = model_dir / "frame_embeddings.safetensors"
    if standalone_path.exists():
        from safetensors.torch import load_file
        state = load_file(str(standalone_path))
        weight = state["frame_embeddings"]
        log.debug("Overrode frame_embeddings from standalone %s", standalone_path)

    # --- Step 3: neither source ---
    if weight is None:
        raise FileNotFoundError(
            f"frame_embeddings weight not found in either the full checkpoint "
            f"(looked for key '{_CKPT_FE_KEY}') or standalone file "
            f"at {standalone_path}"
        )

    return weight


def _anchor_t(T: int, asc_anchor_interval: int, device: torch.device) -> torch.Tensor:
    """Same convention as `_asc_itp.py`: t=0 always anchor, plus multiples
    of `asc_anchor_interval` if > 0."""
    a = torch.zeros(T, dtype=torch.bool, device=device)
    a[0] = True
    if asc_anchor_interval > 0:
        a |= (torch.arange(T, device=device) % asc_anchor_interval == 0)
    return a


def build_asc_vit_kwargs(
    pixel_values_videos: torch.Tensor,   # (N_patches, content)
    video_grid_thw: torch.Tensor,        # (V, 3) long
    keep_mask: torch.Tensor,             # (N_units,) bool — merge-unit granularity
    *,
    asc_anchor_interval: int,
    window_size: int,
    patch_size: int,
    spatial_merge_size: int,
    anchor_t_list: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return (pruned_pixel_values, kwargs) ready to feed `thinker.get_video_features(...)`.

    kwargs keys: `position_ids`, `cu_seqlens`, `cu_window_seqlens`, `window_index`.
    """
    device = keep_mask.device
    merge = int(spatial_merge_size)
    spatial_merge_unit = merge * merge
    vit_merger_window_size = window_size // merge // patch_size

    # ── 1. patch-level keep mask: each kept unit owns 4 contiguous patches ─
    patch_keep_mask = keep_mask.repeat_interleave(spatial_merge_unit)
    assert patch_keep_mask.numel() == pixel_values_videos.shape[0], (
        f"patch_keep_mask {patch_keep_mask.numel()} vs "
        f"pixel_values_videos {pixel_values_videos.shape[0]}"
    )
    pruned_pixels = pixel_values_videos[patch_keep_mask]

    # ── 2. position_ids: index stock full-grid positions by patch mask ─────
    from transformers.vision_utils import get_vision_position_ids
    pos_ids_full = get_vision_position_ids(video_grid_thw, merge)  # (N_patches, 2)
    position_ids = pos_ids_full[patch_keep_mask]

    # ── 3. window_index, cu_window_seqlens, cu_seqlens ─────────────────────
    window_index_parts: list[torch.Tensor] = []
    cu_window_seqlens: list[int] = [0]
    cu_seqlens: list[int] = [0]
    pruned_unit_offset = 0           # offset in pruned-unit space across videos
    keep_mask_offset = 0             # offset into keep_mask for current video

    for v, (T, H, W) in enumerate(video_grid_thw.tolist()):
        T, H, W = int(T), int(H), int(W)
        Hm, Wm = H // merge, W // merge
        n_units_v = T * Hm * Wm

        km_v = keep_mask[keep_mask_offset : keep_mask_offset + n_units_v].reshape(T, Hm, Wm)
        keep_mask_offset += n_units_v

        # pruned_pos_grid[t, hm, wm] = index of this unit in the pruned-unit
        # sequence for this video (only valid at True positions).
        flat = km_v.reshape(-1)
        pruned_pos = torch.cumsum(flat.long(), dim=0) - 1
        pruned_pos_grid = pruned_pos.reshape(T, Hm, Wm)

        # Anchor segments: [a_0, a_1), [a_1, a_2), ..., [a_{K-1}, T)
        if anchor_t_list is not None:
            anchor_t = anchor_t_list[v].to(device=device, dtype=torch.bool)
        else:
            anchor_t = _anchor_t(T, asc_anchor_interval, device)
        anchor_idx = torch.nonzero(anchor_t, as_tuple=False).flatten().tolist()
        segment_bounds = anchor_idx + [T]
        segments = [(segment_bounds[i], segment_bounds[i + 1]) for i in range(len(anchor_idx))]

        # Spatial window grid (matches stock layout; we only change the temporal scope).
        pad_h = (vit_merger_window_size - Hm % vit_merger_window_size) % vit_merger_window_size
        pad_w = (vit_merger_window_size - Wm % vit_merger_window_size) % vit_merger_window_size
        num_windows_h = (Hm + pad_h) // vit_merger_window_size
        num_windows_w = (Wm + pad_w) // vit_merger_window_size

        for (t_start, t_end) in segments:
            seg_unit_count = 0
            for wh in range(num_windows_h):
                hm_lo = wh * vit_merger_window_size
                hm_hi = min((wh + 1) * vit_merger_window_size, Hm)
                for ww in range(num_windows_w):
                    wm_lo = ww * vit_merger_window_size
                    wm_hi = min((ww + 1) * vit_merger_window_size, Wm)

                    # Collect surviving units (t, hm, wm) in this (segment, window).
                    # Order: t outer (within segment), then hm, then wm — matches stock
                    # within-window order (hm, wm) and stacks tubelets inside the window.
                    sub = km_v[t_start:t_end, hm_lo:hm_hi, wm_lo:wm_hi]
                    if not sub.any():
                        continue
                    pos_sub = pruned_pos_grid[t_start:t_end, hm_lo:hm_hi, wm_lo:wm_hi]
                    kept_in_block = pos_sub[sub] + pruned_unit_offset
                    window_index_parts.append(kept_in_block)
                    n_units_in_block = int(kept_in_block.numel())
                    seg_unit_count += n_units_in_block
                    cu_window_seqlens.append(cu_window_seqlens[-1] + n_units_in_block * spatial_merge_unit)

            cu_seqlens.append(cu_seqlens[-1] + seg_unit_count * spatial_merge_unit)

        pruned_unit_offset += int(km_v.sum().item())

    if window_index_parts:
        window_index = torch.cat(window_index_parts, dim=0).to(torch.long)
    else:
        window_index = torch.empty(0, dtype=torch.long, device=device)

    cu_window_seqlens_t = torch.tensor(cu_window_seqlens, dtype=torch.int32, device=device)
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    return pruned_pixels, {
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens_t,
        "cu_window_seqlens": cu_window_seqlens_t,
        "window_index": window_index,
    }
