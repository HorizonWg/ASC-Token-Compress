"""ASC anchor identification + cross-modal anchor binding.

Anchors are the chunks that begin a new segment. They are found by a PySceneDetect
AdaptiveDetector analog running on the visual content signal c_t (per-transition RGB-L1
change, computed by _asc_itp): a transition is a cut when its ratio to the local rolling
baseline exceeds ``adaptive_thr`` AND its absolute change exceeds ``min_content``
(the paper's c_min).

Cross-modal anchor binding folds audio into that one signal before detection:

    s_t = c_t + w * (psi_t / max psi) * v_scale,   v_scale = max(c_min, Q_0.9(c))

where psi_t is the chunk's audio saliency (peak per-token importance over the audio span
that chunk covers). w = 0 recovers video-only detection; larger w lets audio-event onsets
open new segments, while strong visual cuts still dominate and are never displaced.

The resulting boolean anchor_t obeys the [min_seg, max_seg] segment-length constraint and
an anchor-budget cap (least-salient optional anchors are dropped first; length-enforcing
anchors are retained).

Pure tensor / CPU logic; no torch.nn dependency.
"""
from __future__ import annotations

import torch

from asc.models._asc_itp import compute_content_val
from asc.logging_utils import get_logger

log = get_logger("models._asc_anchor")

_EPS = 1e-5


def detect_anchor_cuts(
    content_val: torch.Tensor,   # (T-1,) float, content_val[i] = change at transition i->i+1
    *,
    adaptive_thr: float,
    min_content: float,
    window: int,
    min_seg: int,
) -> list[int]:
    """Return sorted chunk indices (1..T-1) that start a new scene.

    A transition i is a cut when adaptive_ratio > adaptive_thr AND
    content_val > min_content, where adaptive_ratio = cv[i] / (local mean of
    cv over +-window excluding i, + eps). min_seg suppression keeps only the
    highest-cv peak within any min_seg-wide run.

    Assumes finite, non-negative content_val; window/min_seg must be >= 0.
    """
    n = int(content_val.numel())
    if n == 0:
        return []
    cv = content_val.detach().to(torch.float32)

    # adaptive_ratio via a windowed local mean excluding the center.
    ratios = torch.zeros(n, dtype=torch.float32)
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        s = float(cv[lo:hi].sum().item()) - float(cv[i].item())
        cnt = (hi - lo) - 1
        local_mean = (s / cnt) if cnt > 0 else 0.0
        ratios[i] = cv[i] / (local_mean + _EPS)

    cand = [
        i for i in range(n)
        if ratios[i] > adaptive_thr and float(cv[i].item()) > min_content
    ]

    # min_seg suppression: greedy by descending cv; accept a candidate only if
    # it is >= min_seg away from every already-accepted cut. Transition index i
    # means a boundary between chunk i and i+1, i.e. anchor at chunk i+1.
    accepted: list[int] = []
    for i in sorted(cand, key=lambda j: float(cv[j].item()), reverse=True):
        anchor = i + 1
        if all(abs(anchor - (a + 1)) >= min_seg for a in accepted):
            accepted.append(i)
    return sorted(accepted)


def _enforce_max_seg(
    bounds: list[int],
    T: int,
    max_seg: int,
) -> set[int]:
    """Return the set of MANDATORY anchor chunk-starts that split every gap to
    <= max_seg, by EVEN division within each oversized gap.

    An oversized gap (> max_seg) only occurs where no scene cut was detected,
    i.e. a static stretch, so uniform splitting is appropriate; salient
    placement is handled upstream by detect_anchor_cuts. Even division into
    ceil(gap/max_seg) pieces guarantees every piece <= max_seg, and >= min_seg
    whenever max_seg >= 2*min_seg-1 (true for the 16/4 defaults).

    `bounds` is an iterable of anchor starts; it is sorted internally. The
    caller passes the current anchor set (which always contains 0).
    """
    mandatory: set[int] = set()
    starts = sorted(bounds)
    starts_ext = starts + [T]
    for a, b in zip(starts_ext[:-1], starts_ext[1:]):
        gap = b - a
        if gap <= max_seg:
            continue
        n_pieces = -(-gap // max_seg)  # ceil(gap / max_seg)
        for j in range(1, n_pieces):
            c = a + round(j * gap / n_pieces)
            mandatory.add(c)
    return mandatory


def _fuse_salience(
    content_val: torch.Tensor,   # (T-1,) video RGB-L1 change
    audio_salience: torch.Tensor,   # (T,) per-chunk audio salience
    audio_weight: float,
    min_content: float,
) -> torch.Tensor:
    """Joint video+audio detection signal, in the video's native RGB-L1 units.

    audio_cv[i] = salience of the chunk entered at transition i (chunk i+1). Audio is
    unit-normalised (by its own max) and rescaled to a visual-cut magnitude
    ``v_scale = max(min_content, p90(content_val))`` — i.e. a full-strength audio onset is
    made comparable to the smallest change a *visual* cut must clear (``min_content``), so
    ``audio_weight`` reads as "an audio onset is worth this many visual cuts". Adding it to
    content_val (kept in RGB units) leaves ``min_content`` / ``adaptive_thr`` meaningful,
    lets an audio onset clear the cut floor even over a visually static stretch, and keeps
    a genuine visual cut (large content_val) ranking above any pure-audio onset — so real
    scene cuts are never displaced. audio_weight == 0 returns content_val unchanged.
    """
    v = content_val.detach().to(torch.float32).reshape(-1)
    a = audio_salience.detach().to(torch.float32).reshape(-1)[1:]  # (T-1,)
    a_max = float(a.max()) if a.numel() else 0.0
    if audio_weight <= 0.0 or a_max <= 0.0 or v.numel() == 0:
        return v
    a_unit = a / (a_max + _EPS)                       # [0, 1]
    v_scale = max(float(min_content), float(torch.quantile(v, 0.9)))
    return v + audio_weight * a_unit * v_scale


def compute_asc_anchor_t(
    content_val: torch.Tensor,   # (T-1,) float
    *,
    T: int,
    adaptive_thr: float,
    min_content: float,
    window: int,
    min_seg: int,
    max_seg: int,
    budget_cap_units: float,     # max total forced-anchor UNITS (n_anchor * Hm*Wm)
    units_per_frame: int = 1,    # Hm*Wm; used to convert cap to an anchor count
    audio_salience: torch.Tensor | None = None,   # (T,) per-chunk audio salience
    audio_weight: float = 0.0,   # magnitude of audio intervention (0 = video-only)
) -> torch.Tensor:
    """Full pipeline: detect -> enforce max_seg -> budget cap -> anchor_t.

    Cross-modal anchor binding: when ``audio_salience`` (length T) is given with
    ``audio_weight > 0``, video and audio are fused into a SINGLE detection signal
    (``_fuse_salience``) and the one existing scene-cut detector runs on it — so vision and
    audio JOINTLY decide every segment boundary through one unified mechanism. Audio-event
    onsets thus create new cuts (naturally breaking up over-long, keyframe-only segments),
    while strong visual cuts always dominate the fused signal and are never displaced. The
    anchor count is free to grow (up to the ``max_anchors`` budget cap). ``audio_weight ==
    0`` (or no audio) is byte-identical to the video-only v2 path.
    """
    assert content_val.numel() == T - 1, (
        f"content_val length {content_val.numel()} != T-1 ({T - 1})"
    )
    anchor_t = torch.zeros(T, dtype=torch.bool)
    anchor_t[0] = True
    if T <= min_seg:
        return anchor_t

    # Joint detection signal: fused video+audio saliency, or video-only when w == 0.
    use_audio = (
        audio_salience is not None
        and audio_weight > 0.0
        and int(audio_salience.numel()) == T
    )
    detect_signal = (
        _fuse_salience(content_val, audio_salience, audio_weight, min_content)
        if use_audio else content_val
    )

    # Step 1: detected optional cuts (transition indices) -> anchor starts (i+1)
    cuts = detect_anchor_cuts(
        detect_signal, adaptive_thr=adaptive_thr, min_content=min_content,
        window=window, min_seg=min_seg,
    )
    # anchor start = i+1; drop cuts that would leave a first/last segment < min_seg
    # (detect_anchor_cuts only spaces cuts against each other, not the 0/T boundaries)
    optional = {i + 1 for i in cuts if min_seg <= (i + 1) <= T - min_seg}

    # Step 2: mandatory inserts so every gap <= max_seg
    bounds = sorted({0} | optional)
    mandatory = _enforce_max_seg(bounds, T, max_seg)
    mandatory.add(0)

    # Step 3: budget cap — keep all mandatory, drop optional (low joint-salience first)
    max_anchors = max(1, int(budget_cap_units // max(1, units_per_frame)))
    keep = set(mandatory)
    optional_only = sorted(
        optional - mandatory,
        key=lambda c: float(detect_signal[c - 1].item()), reverse=True,
    )
    for c in optional_only:
        if len(keep) >= max_anchors:
            break
        keep.add(c)
    # re-enforce max_seg in case cap left a gap too large
    keep |= _enforce_max_seg(sorted(keep), T, max_seg)

    for c in keep:
        if 0 <= c < T:
            anchor_t[c] = True
    return anchor_t


def asc_anchor_t_per_video(
    video_grid_thw: torch.Tensor,
    pixel_values_videos: torch.Tensor,
    *,
    spatial_merge_size: int,
    prune_rate: float,
    adaptive_thr: float,
    min_content: float,
    window: int,
    min_seg: int,
    max_seg: int,
    budget_cap_ratio: float,
    audio_salience_list: list[torch.Tensor | None] | None = None,
    audio_weight: float = 0.0,
) -> list[torch.Tensor]:
    """Per-video anchor_t for ASC models.

    For each video: content_val = compute_content_val(...); the forced-anchor
    budget is budget_cap_ratio * (1 - prune_rate) * N units (N = T*Hm*Wm), i.e.
    at most budget_cap_ratio of the kept-token budget goes to full anchors, the
    rest to EMA-triggered patches. Returns one BoolTensor[T] per video on the
    pixel tensor's device.

    ``audio_salience_list`` (optional, for cross-modal binding): per-video (T,) saliency;
    when present with ``audio_weight > 0`` the corresponding video's anchors are
    chosen cross-modally (see compute_asc_anchor_t). Entries may be None to skip
    audio for that video.
    """
    merge = spatial_merge_size
    keep_target_ratio = 1.0 - float(prune_rate)
    out: list[torch.Tensor] = []
    px_offset = 0
    for i, (T, H, W) in enumerate(video_grid_thw.tolist()):
        T, H, W = int(T), int(H), int(W)
        n_patches = T * H * W
        vid_px = pixel_values_videos[px_offset: px_offset + n_patches]
        px_offset += n_patches

        Hm, Wm = H // merge, W // merge
        units_per_frame = Hm * Wm
        N = T * units_per_frame
        budget_cap_units = budget_cap_ratio * keep_target_ratio * N

        content_val = compute_content_val(vid_px, (T, H, W), merge)
        a_sal = (
            audio_salience_list[i]
            if audio_salience_list is not None and i < len(audio_salience_list)
            else None
        )
        at = compute_asc_anchor_t(
            content_val, T=T,
            adaptive_thr=adaptive_thr, min_content=min_content, window=window,
            min_seg=min_seg, max_seg=max_seg,
            budget_cap_units=budget_cap_units, units_per_frame=units_per_frame,
            audio_salience=a_sal, audio_weight=audio_weight,
        )
        out.append(at.to(pixel_values_videos.device))
    return out
