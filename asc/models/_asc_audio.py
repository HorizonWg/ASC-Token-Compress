"""ASC audio consolidation — importance anchors + adjacency-bounded residual merge.

Training-free, adds no parameters. Two roles of kept tokens:
  * anchor  — top-importance tokens, kept verbatim (frozen), and acting as hard merge
              boundaries;
  * context — hosts allocated per anchor-bounded interval (by length, for temporal
              coverage) that absorb their nearest neighbours via a bounded residual.

Merging is strictly within an anchor-bounded interval (never crosses an anchor), assigns
each non-host token to its nearest host in time (1-D Voronoi -> contiguous cells), and
folds at most ``g`` most-similar cell tokens into the host; the rest are dropped. The kept
count is exactly ``round(anchor_rate*A) + round(context_rate*A)`` (residual merge does not
change the count), giving precise budget control. Importance is passed in — this module is
agnostic to its source (encoder received-attention mass in the model path).

Pure tensor/CPU logic, no HF dependency.
"""
from __future__ import annotations

import torch

MERGE_G = 3          # default max tokens merged into each context host
_EPS = 1e-6


def _round_int(x: float) -> int:
    # round-half-away-from-zero to match Python's round() intent on .5 without banker's bias
    return int(torch.round(torch.tensor(float(x))).item())


def partition_intervals(A: int, anchor_sorted: list[int]) -> list[tuple[int, int]]:
    """Maximal contiguous runs of non-anchor indices in [0, A), half-open.

    Anchors split the timeline; each returned interval sits between two anchors (or an
    anchor and a sequence edge), so merging inside an interval never crosses an anchor.
    """
    anchors = set(anchor_sorted)
    intervals: list[tuple[int, int]] = []
    run_start: int | None = None
    for i in range(A):
        if i in anchors:
            if run_start is not None:
                intervals.append((run_start, i))
                run_start = None
        elif run_start is None:
            run_start = i
    if run_start is not None:
        intervals.append((run_start, A))
    return intervals


def allocate_hosts(lengths: list[int], n_context: int) -> list[int]:
    """Distribute n_context host slots across intervals ∝ length (largest remainder).

    Each interval gets at most its own length. Assumes sum(lengths) >= n_context (the
    caller guarantees this via n_context <= A - n_anchor). Returns per-interval counts
    summing exactly to n_context.
    """
    total = sum(lengths)
    if n_context <= 0 or total <= 0:
        return [0] * len(lengths)
    raw = [n_context * l / total for l in lengths]
    base = [min(int(r), lengths[i]) for i, r in enumerate(raw)]
    remaining = n_context - sum(base)
    if remaining > 0:
        # rank intervals with spare capacity by fractional remainder (desc)
        order = sorted(
            range(len(lengths)),
            key=lambda i: (raw[i] - int(raw[i])),
            reverse=True,
        )
        for i in order:
            if remaining <= 0:
                break
            if base[i] < lengths[i]:
                base[i] += 1
                remaining -= 1
        # if still remaining (all fractional exhausted), top up any spare capacity
        while remaining > 0:
            progressed = False
            for i in range(len(lengths)):
                if remaining <= 0:
                    break
                if base[i] < lengths[i]:
                    base[i] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
    return base


def _merge_host(
    host_vec: torch.Tensor,
    cell_embeds: torch.Tensor,
    g: int,
) -> torch.Tensor:
    """Residual-merge up to g most-similar cell tokens into the host.

    host = (host + Σ ω_i x_i) / (1 + Σ ω_i), ω = softmax(cos(x_i, host)). With softmax the
    residual weight sums to 1, so the host keeps ~half its identity even for large cells.
    """
    m = cell_embeds.shape[0]
    if m == 0 or g <= 0:
        return host_vec
    hf = host_vec.float()
    cf = cell_embeds.float()
    h_norm = hf / (hf.norm() + _EPS)
    c_norm = cf / (cf.norm(dim=-1, keepdim=True) + _EPS)
    sim = c_norm @ h_norm  # (m,)
    k = min(int(g), m)
    top_sim, top_idx = torch.topk(sim, k)
    weights = torch.softmax(top_sim, dim=0)  # (k,), sums to 1
    merged = (cf[top_idx] * weights.unsqueeze(-1)).sum(dim=0)
    new_host = (hf + merged) / (1.0 + weights.sum())
    return new_host.to(host_vec.dtype)


def consolidate_audio(
    importance: torch.Tensor,
    audio_embeds: torch.Tensor,
    anchor_rate: float,
    context_rate: float,
    g: int = MERGE_G,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress one video's audio tokens.

    Args:
      importance:   (A,) per-token importance (encoder received-attention mass).
      audio_embeds: (A, D) encoded audio token embeddings (in time order).
      anchor_rate:  fraction of A kept verbatim as frozen anchors.
      context_rate: fraction of A kept as residual-merge hosts.
      g:            max tokens merged into each host (rest dropped).

    Returns:
      keep_idx:  (K,) LongTensor of kept audio-local indices, sorted ascending (time order),
                 K = round(anchor_rate*A) + round(context_rate*A).
      kept_embeds: (K, D) embeddings — anchors verbatim, hosts residual-updated.

    Identity (all tokens, embeds unchanged) when anchor_rate+context_rate <= 0, A == 0, or
    the keep target >= A.
    """
    A = int(audio_embeds.shape[0])
    device = audio_embeds.device
    if A == 0 or (anchor_rate + context_rate) <= 0.0:
        return torch.arange(A, dtype=torch.long, device=device), audio_embeds
    # training-free / inference-only: never backprop through compression
    audio_embeds = audio_embeds.detach()

    n_anchor = max(0, min(A, _round_int(anchor_rate * A)))
    n_context = max(0, min(A - n_anchor, _round_int(context_rate * A)))
    keep_total = n_anchor + n_context
    if keep_total >= A or keep_total <= 0:
        if keep_total >= A:
            return torch.arange(A, dtype=torch.long, device=device), audio_embeds
        # keep_total == 0 only reachable if both rounds hit 0 despite rate>0 -> keep 1 anchor
        n_anchor = 1

    imp = importance.reshape(-1).float().to(device)
    assert imp.numel() == A, f"importance length {imp.numel()} != audio tokens {A}"

    # ---- anchors: top-importance, frozen, and merge boundaries ----
    if n_anchor > 0:
        anchor_idx = torch.topk(imp, n_anchor).indices
        anchor_sorted = sorted(int(i) for i in anchor_idx.tolist())
    else:
        anchor_sorted = []
    anchor_set = set(anchor_sorted)

    # ---- context hosts: allocate across anchor-bounded intervals by length ----
    intervals = partition_intervals(A, anchor_sorted)
    lengths = [e - s for s, e in intervals]
    host_counts = allocate_hosts(lengths, n_context)

    host_idx_list: list[int] = []
    # host_global_idx -> merged embedding
    host_new: dict[int, torch.Tensor] = {}

    for (s, e), hc in zip(intervals, host_counts):
        if hc <= 0:
            continue
        seg_imp = imp[s:e]
        # pick host positions by importance within the interval
        host_local = torch.topk(seg_imp, min(hc, e - s)).indices
        hosts = sorted(int(s + p) for p in host_local.tolist())
        host_idx_list.extend(hosts)

        # assign every non-host token in the interval to its nearest host (1-D Voronoi)
        hosts_t = torch.tensor(hosts, dtype=torch.long, device=device)
        # cell members per host (contiguous), excluding hosts and anchors (anchors aren't
        # in this interval by construction)
        cell_members: dict[int, list[int]] = {h: [] for h in hosts}
        for t in range(s, e):
            if t in cell_members:  # t is a host itself
                continue
            j = int(torch.argmin((hosts_t - t).abs()).item())
            cell_members[hosts[j]].append(t)

        for h in hosts:
            members = cell_members[h]
            if not members:
                host_new[h] = audio_embeds[h]
                continue
            cell = audio_embeds[torch.tensor(members, dtype=torch.long, device=device)]
            host_new[h] = _merge_host(audio_embeds[h], cell, g)

    keep_idx_sorted = sorted(anchor_set | set(host_idx_list))

    keep_idx = torch.tensor(keep_idx_sorted, dtype=torch.long, device=device)

    rows: list[torch.Tensor] = []
    for i in keep_idx_sorted:
        if i in host_new:
            rows.append(host_new[i])
        else:  # anchor -> verbatim
            rows.append(audio_embeds[i])
    kept_embeds = torch.stack(rows, dim=0).to(audio_embeds.dtype)
    return keep_idx, kept_embeds
