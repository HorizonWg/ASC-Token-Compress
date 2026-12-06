"""Helpers shared by the Qwen2.5 and Qwen3 ASC adapters."""

from __future__ import annotations

import torch

N_FRAME_EMBEDDINGS: int = 16   # max segment-relative frame index the ViT can embed


def compute_frame_ids(
    video_grid_thw: torch.Tensor,
    keep_mask: torch.Tensor,
    asc_anchor_interval: int,
    spatial_merge_size: int,
    anchor_t_list: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """frame_id (segment-relative temporal index) per surviving patch.

    For chunk *t* inside a segment starting at *t_start*, frame_id = t - t_start, clamped
    to ``N_FRAME_EMBEDDINGS - 1``. Every spatial-merge unit (and its constituent patches)
    inherits the chunk's frame_id, so the result matches the row order of the pruned
    pixel tensor.
    """
    device = keep_mask.device
    merge = spatial_merge_size

    unit_fid_parts: list[torch.Tensor] = []
    for v, (T, H, W) in enumerate(video_grid_thw.tolist()):
        T, H, W = int(T), int(H), int(W)
        Hm, Wm = H // merge, W // merge
        if anchor_t_list is not None:
            at = anchor_t_list[v].to(device)
            assert bool(at[0]), "anchor_t must mark chunk 0 as a segment start"
            seg_start = torch.zeros(T, dtype=torch.long, device=device)
            for s in torch.nonzero(at, as_tuple=False).flatten().tolist():
                seg_start[s:] = s
            fids = (torch.arange(T, device=device) - seg_start).clamp_(max=N_FRAME_EMBEDDINGS - 1)
        else:
            fids = torch.arange(T, device=device, dtype=torch.long) % asc_anchor_interval
        unit_fid_parts.append(fids.view(T, 1, 1).expand(T, Hm, Wm).reshape(-1))

    kept_unit_fids = torch.cat(unit_fid_parts)[keep_mask]
    return kept_unit_fids.repeat_interleave(merge * merge)


def segment_lengths_from_anchor_t(anchor_t_list: list[torch.Tensor] | None) -> list[int]:
    """Anchor-segment lengths in temporal chunks, across all videos in the sample."""
    if not anchor_t_list:
        return []
    lengths: list[int] = []
    for at in anchor_t_list:
        T = int(at.shape[0])
        pos = torch.nonzero(at, as_tuple=False).flatten().tolist()
        if not pos:
            continue
        bounds = pos + [T]
        lengths.extend(int(bounds[j + 1] - bounds[j]) for j in range(len(pos)))
    return lengths


def audio_salience_per_chunk(T: int, imp: torch.Tensor) -> torch.Tensor | None:
    """Pool per-token audio importance (A,) onto T video chunks by proportional time.

    Chunk t owns audio tokens [t*A//T, (t+1)*A//T); its salience is the peak importance
    in that span, since event onsets show up as peaks.
    """
    A = int(imp.numel())
    if A == 0 or T <= 0:
        return None
    sal = imp.new_zeros(T)
    for t in range(T):
        s, e = (t * A) // T, ((t + 1) * A) // T
        if e > s:
            sal[t] = imp[s:e].max()
    return sal
