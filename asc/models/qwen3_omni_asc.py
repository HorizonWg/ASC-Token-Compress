"""Anchor-Segment Consolidation (ASC) on Qwen3-Omni-MoE.

Qwen3 counterpart of ``qwen2_5_omni_asc``; see that module for the method description.
Three Qwen3-specific differences:

* **ViT kwargs.** Qwen3's ViT takes bilinear interpolation indices/weights plus explicit
  ``position_ids`` and ``cu_seqlens`` rather than Qwen2.5's window index, so this module
  builds them itself. Anchor segments become the ``cu_seqlens`` attention groups.
* **DeepStack.** ``get_video_features`` also returns per-layer deepstack features. The
  ViT only ever sees kept patches, so these come out already pruned and pass through
  untouched; they index video units only, so audio cropping cannot disturb them.
* **Audio importance alignment.** Qwen3 does its conv stride-2 downsampling *before* the
  transformer layers, so the last layer's sequence length already equals the final audio
  token count -- importance maps 1:1, with no post-encoder pooling.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_position_ids,
)

from asc.logging_utils import get_logger
from asc.models._asc_anchor import asc_anchor_t_per_video
from asc.models._asc_audio import consolidate_audio
from asc.models._asc_common import (
    N_FRAME_EMBEDDINGS,
    audio_salience_per_chunk,
    compute_frame_ids,
    segment_lengths_from_anchor_t,
)
from asc.models._asc_itp import itp_compute_keep_mask
from asc.models._asc_vit import load_frame_embeddings_weight
from asc.models.base import ModelInputs
from asc.models.qwen3_omni import Qwen3Omni, sample_token

ASC_ANCHOR_INTERVAL:  int   = 4
ASC_DEBIAS:           bool  = True
ASC_ALPHA:            float = 0.8
ASC_MAX_BISECT_ITERS: int   = 4
ASC_TOL:              float = 0.02

log = get_logger("models.qwen3_omni_asc")


def build_asc_vit_kwargs(
    video_grid_thw: torch.Tensor,
    patch_keep_mask: torch.Tensor,
    spatial_merge_size: int,
    num_grid_per_side: int,
    asc_anchor_interval: int,
    *,
    anchor_t_list: list[torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """ViT kwargs for the pruned patch sequence.

    Bilinear indices/weights and position ids are computed on the full grid and then
    indexed by the keep mask, so every surviving patch keeps the position it had in the
    original grid. ``cu_seqlens`` groups patches by anchor segment, which is what widens
    attention from per-tubelet to segment-wide.
    """
    merge = spatial_merge_size

    full_bilinear_indices, full_bilinear_weights = get_vision_bilinear_indices_and_weights(
        video_grid_thw, num_grid_per_side, merge,
    )
    full_position_ids = get_vision_position_ids(video_grid_thw, merge)

    cu_seqlens_parts: list[int] = [0]
    keep_mask_offset = 0
    for v, (T, H, W) in enumerate(video_grid_thw.tolist()):
        T, H, W = int(T), int(H), int(W)
        n_patches_v = T * H * W
        mask_v = patch_keep_mask[keep_mask_offset: keep_mask_offset + n_patches_v]
        kept_per_frame = mask_v.reshape(T, H * W).sum(dim=1).tolist()

        if anchor_t_list is not None:
            starts = torch.nonzero(anchor_t_list[v], as_tuple=False).flatten().tolist()
            seg_bounds = starts + [T]
            segments = [(seg_bounds[i], seg_bounds[i + 1]) for i in range(len(starts))]
        else:
            segments = [(t_start, min(t_start + asc_anchor_interval, T))
                        for t_start in range(0, T, max(asc_anchor_interval, 1))]

        for t_start, t_end in segments:
            seg_patches = sum(kept_per_frame[t_start:t_end])
            if seg_patches > 0:
                cu_seqlens_parts.append(cu_seqlens_parts[-1] + int(seg_patches))

        keep_mask_offset += n_patches_v

    return {
        "bilinear_indices": full_bilinear_indices[:, patch_keep_mask],
        "bilinear_weights": full_bilinear_weights[:, patch_keep_mask],
        "position_ids": full_position_ids[patch_keep_mask],
        "cu_seqlens": torch.tensor(cu_seqlens_parts, dtype=torch.int32,
                                   device=video_grid_thw.device),
    }


class Qwen3OmniASC(Qwen3Omni):
    name = "qwen3-omni-30b-a3b-instruct-asc"

    def __init__(self, path: str, *, attn_impl: str = "flash_attention_2",
                 prune_rate: float = 0.0, is_thinking: bool = False,
                 asc_anchor_interval: int = ASC_ANCHOR_INTERVAL,
                 asc_adaptive_thr: float = 2.0, asc_c_min: float = 8.0,
                 asc_window: int = 2, asc_min_segment: int = 4,
                 asc_max_segment: int = 16, asc_budget_cap_ratio: float = 0.8,
                 asc_audio_anchor_rate: float = 0.0, asc_audio_context_rate: float = 0.0,
                 asc_merge_g: int = 3, asc_audio_weight: float = 0.0) -> None:
        super().__init__(path, attn_impl=attn_impl, is_thinking=is_thinking)
        self.prune_rate = float(prune_rate)
        self.asc_anchor_interval = int(asc_anchor_interval)
        self.asc_adaptive_thr = float(asc_adaptive_thr)
        self.asc_c_min = float(asc_c_min)
        self.asc_window = int(asc_window)
        self.asc_min_segment = int(asc_min_segment)
        self.asc_max_segment = int(asc_max_segment)
        self.asc_budget_cap_ratio = float(asc_budget_cap_ratio)
        self.asc_audio_anchor_rate = float(asc_audio_anchor_rate)
        self.asc_audio_context_rate = float(asc_audio_context_rate)
        self.asc_merge_g = int(asc_merge_g)
        self.asc_audio_weight = float(asc_audio_weight)

        self.last_prune_stats: Optional[dict] = None

        self._vit_hidden_size: int | None = None
        self._vit_num_grid_per_side: int | None = None
        self.frame_embeddings: nn.Embedding | None = None
        self._audio_importance: torch.Tensor | None = None
        self._imp_pre: torch.Tensor | None = None
        self._warned_multivideo = False

    # ------------------------------------------------------------------ setup
    def load(self, device: str, dtype) -> None:
        super().load(device, dtype)
        vc = self.model.config.vision_config
        self._vit_hidden_size = int(vc.hidden_size)
        self._vit_num_grid_per_side = int(vc.num_position_embeddings ** 0.5)

        self.frame_embeddings = nn.Embedding(N_FRAME_EMBEDDINGS, self._vit_hidden_size)
        self.frame_embeddings.weight.data.copy_(load_frame_embeddings_weight(self.path))
        self.frame_embeddings = self.frame_embeddings.to(device=device, dtype=dtype)

        if self._audio_enabled() or self._cross_modal_anchor_on():
            self._install_audio_hooks()

        if self.prune_rate <= 0:
            log.warning("prune_rate=%.3f <= 0: anchor selection only runs during pruning, "
                        "so this degenerates to the baseline.", self.prune_rate)
        log.info(
            "Qwen3OmniASC ready: prune_rate=%.3f; anchors: adaptive_thr=%.3f c_min=%.3f "
            "window=%d seg=[%d,%d] cap=%.2f w=%.3f; audio: anchor_rate=%.3f "
            "context_rate=%.3f g=%d",
            self.prune_rate, self.asc_adaptive_thr, self.asc_c_min, self.asc_window,
            self.asc_min_segment, self.asc_max_segment, self.asc_budget_cap_ratio,
            self.asc_audio_weight, self.asc_audio_anchor_rate,
            self.asc_audio_context_rate, self.asc_merge_g,
        )

    # ---------------------------------------------------------------- helpers
    def _spatial_merge(self) -> int:
        return int(getattr(self.processor.image_processor, "merge_size", 2))

    def _video_token_id(self) -> int:
        return int(self.model.config.video_token_id)

    def _audio_token_id(self) -> int:
        return int(self.model.config.audio_token_id)

    def _audio_enabled(self) -> bool:
        return self.asc_audio_anchor_rate + self.asc_audio_context_rate > 0.0

    def _cross_modal_anchor_on(self) -> bool:
        return self.asc_audio_weight > 0.0

    def _asc_should_run(self, inputs: ModelInputs) -> bool:
        if inputs.get("pixel_values_videos") is None:
            return False
        return self.prune_rate > 0 or (
            self._audio_enabled() and inputs.get("input_features") is not None
        )

    # ---- audio importance (received-attention mass, last encoder layer) --------
    def _install_audio_hooks(self) -> None:
        enc = self.model.audio_tower
        enc.layers[-1].self_attn.register_forward_pre_hook(self._attn_pre_hook, with_kwargs=True)
        enc.register_forward_hook(self._enc_align_hook, with_kwargs=True)

    def _attn_pre_hook(self, module, args, kwargs):
        """Per-token received-attention mass at the last encoder layer.

        received-mass_j = mean over heads and over queries u within j's cu_seqlens chunk
        of softmax_j(Q_u K_j^T / sqrt(d)). The Qwen3 audio attention takes
        ``(hidden_states, cu_seqlens)`` positionally.
        """
        hs = kwargs.get("hidden_states", args[0] if args else None)
        cu = kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None)
        if hs is None or cu is None:
            self._imp_pre = None
            return
        with torch.no_grad():
            seq_len = hs.shape[0]
            q = module.q_proj(hs).reshape(seq_len, module.num_heads, -1).transpose(0, 1)
            k = module.k_proj(hs).reshape(seq_len, module.num_heads, -1).transpose(0, 1)
            scale = q.shape[-1] ** -0.5
            H = q.shape[0]
            imp = q.new_zeros(seq_len, dtype=torch.float32)
            bounds = cu.tolist()
            for i in range(len(bounds) - 1):
                s, e = int(bounds[i]), int(bounds[i + 1])
                if e <= s:
                    continue
                qc, kc = q[:, s:e, :].float(), k[:, s:e, :].float()
                attn = torch.softmax((qc @ kc.transpose(-1, -2)) * scale, dim=-1)
                imp[s:e] = attn.sum(dim=(0, 1)) / float(H * (e - s))
            self._imp_pre = imp

    def _enc_align_hook(self, module, args, kwargs, output):
        """Importance maps 1:1 onto the final audio tokens (downsampling happens in the
        conv stem, before the transformer layers)."""
        imp_pre = self._imp_pre
        if imp_pre is None:
            self._audio_importance = None
            return
        A_out = int(output.last_hidden_state.shape[0])
        assert imp_pre.numel() == A_out, (
            f"importance length {imp_pre.numel()} != audio tokens {A_out}"
        )
        self._audio_importance = imp_pre

    # ------------------------------------------------------- stage 1: anchors
    def _compute_anchor_t(self, video_grid_thw, pixel_values_videos) -> list[torch.Tensor]:
        """Scene-cut anchors, optionally with audio salience fused into the signal."""
        audio_salience_list = None
        if (self._cross_modal_anchor_on()
                and self._audio_importance is not None
                and video_grid_thw is not None):
            if int(video_grid_thw.shape[0]) != 1:
                # Audio is a single interleaved stream, so the proportional mapping is
                # only well-defined for one video; fall back to video-only anchors.
                if not self._warned_multivideo:
                    log.warning("%d videos in one sample; cross-modal anchor binding needs "
                                "a single video, using video-only anchors.",
                                int(video_grid_thw.shape[0]))
                    self._warned_multivideo = True
            else:
                T = int(video_grid_thw[0][0].item())
                imp = self._audio_importance.reshape(-1).float().to(pixel_values_videos.device)
                sal = audio_salience_per_chunk(T, imp)
                if sal is not None:
                    audio_salience_list = [sal]

        return asc_anchor_t_per_video(
            video_grid_thw, pixel_values_videos,
            spatial_merge_size=self._spatial_merge(),
            prune_rate=self.prune_rate,
            adaptive_thr=self.asc_adaptive_thr,
            min_content=self.asc_c_min,
            window=self.asc_window,
            min_seg=self.asc_min_segment,
            max_seg=self.asc_max_segment,
            budget_cap_ratio=self.asc_budget_cap_ratio,
            audio_salience_list=audio_salience_list,
            audio_weight=self.asc_audio_weight,
        )

    # --------------------------------------------------------------- pipeline
    def _apply_asc(self, inputs: ModelInputs) -> dict[str, torch.Tensor]:
        """Run the full ASC pipeline and return the LLM inputs for the pruned sequence."""
        thinker = self.model
        device = self.device

        # Clear stale importance so a no-audio sample can't reuse the previous sample's
        # curve; the encoder hooks repopulate it when audio is present.
        self._audio_importance = None

        input_ids: torch.Tensor = inputs["input_ids"]
        pixel_values_videos = inputs.get("pixel_values_videos")
        video_grid_thw = inputs.get("video_grid_thw")
        input_features = inputs.get("input_features")
        feature_attention_mask = inputs.get("feature_attention_mask")
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        inputs_embeds = thinker.get_input_embeddings()(input_ids)

        if input_features is not None:
            audio_features = thinker.get_audio_features(
                input_features, feature_attention_mask, return_dict=True
            ).last_hidden_state.to(device=device, dtype=inputs_embeds.dtype)
            _, _, audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

        # Stage 1 + 2: anchors -> segments -> Integrate-and-Trigger keep mask.
        anchor_t_list = self._compute_anchor_t(video_grid_thw, pixel_values_videos)

        keep_video_mask, bisect_iters, anchor_t_used = itp_compute_keep_mask(
            pixel_values_videos, video_grid_thw, self.prune_rate, self._spatial_merge(),
            alpha=ASC_ALPHA, debias=ASC_DEBIAS,
            asc_anchor_interval=self.asc_anchor_interval,
            max_iter=ASC_MAX_BISECT_ITERS, tol=ASC_TOL,
            anchor_t_list=anchor_t_list,
        )

        merge = self._spatial_merge()
        patch_keep_mask = keep_video_mask.repeat_interleave(merge * merge)
        pruned_pixels = pixel_values_videos[patch_keep_mask]

        vit_kwargs = build_asc_vit_kwargs(
            video_grid_thw, patch_keep_mask, merge, self._vit_num_grid_per_side,
            self.asc_anchor_interval, anchor_t_list=anchor_t_used,
        )

        frame_ids = compute_frame_ids(
            video_grid_thw, keep_video_mask, self.asc_anchor_interval, merge,
            anchor_t_list=anchor_t_used,
        )
        frame_emb = self.frame_embeddings(frame_ids.to(device))

        def _add_frame_emb(_module, _inp, output):
            return output + frame_emb

        handle = thinker.visual.patch_embed.register_forward_hook(_add_frame_emb)
        try:
            video_outputs = thinker.get_video_features(
                pruned_pixels, video_grid_thw, return_dict=True, **vit_kwargs,
            )
            video_embeds = video_outputs.pooler_output.to(device=device, dtype=inputs_embeds.dtype)
            deepstack_features = video_outputs.deepstack_features
        finally:
            handle.remove()

        total_v = int(keep_video_mask.numel())
        kept_v = int(keep_video_mask.sum().item())
        assert video_embeds.shape[0] == kept_v, (
            f"ViT output unit count {video_embeds.shape[0]} != kept units {kept_v}"
        )

        pruned_deepstack = None
        if deepstack_features is not None:
            pruned_deepstack = [ds.to(device=device, dtype=inputs_embeds.dtype)
                                for ds in deepstack_features]

        self.last_prune_stats = {
            "kept_video_tokens": kept_v,
            "total_video_tokens": total_v,
            "kept_ratio": (kept_v / total_v) if total_v else 1.0,
            "bisect_iters": int(bisect_iters),
            "segment_lengths": segment_lengths_from_anchor_t(anchor_t_used),
        }

        return self._reconstruct_pruned_sequence(
            inputs=inputs, input_ids=input_ids, inputs_embeds=inputs_embeds,
            keep_video_mask=keep_video_mask, pruned_video_embeds=video_embeds,
            pruned_deepstack=pruned_deepstack, attention_mask=attention_mask,
            total_v=total_v, kept_v=kept_v,
        )

    def _reconstruct_pruned_sequence(self, *, inputs, input_ids, inputs_embeds,
                                     keep_video_mask, pruned_video_embeds, pruned_deepstack,
                                     attention_mask, total_v, kept_v):
        """Crop the pruned video -- and, when enabled, the consolidated audio -- out of
        the sequence.

        Positions come from the original unpruned ``get_rope_index`` and are gathered at
        the surviving indices. ``visual_pos_masks`` is recomputed after the crop; the
        deepstack features index video units only, so audio cropping cannot affect them.
        """
        thinker = self.model
        device = self.device
        vid = self._video_token_id()
        input_features = inputs.get("input_features")
        feature_attention_mask = inputs.get("feature_attention_mask")

        assert input_ids.shape[0] == 1, "ASC supports batch size 1 only"
        L = input_ids.shape[1]

        video_pos = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
        assert video_pos.numel() == total_v, (
            f"video token count mismatch: input_ids has {video_pos.numel()}, mask has {total_v}"
        )
        keep_seq = torch.ones(L, dtype=torch.bool, device=device)
        keep_seq[video_pos[~keep_video_mask]] = False

        # Stage 3: audio consolidation.
        do_audio = self._audio_enabled() and input_features is not None
        A = kept_audio_v = 0
        if do_audio:
            a_pos = (input_ids[0] == self._audio_token_id()).nonzero(as_tuple=True)[0]
            A = int(a_pos.numel())
        if do_audio and A > 0:
            importance = self._audio_importance
            assert importance is not None, "audio importance not captured by the encoder hooks"
            assert importance.numel() == A, (
                f"importance length {importance.numel()} != audio tokens in sequence {A}"
            )

            keep_local, kept_embeds = consolidate_audio(
                importance.to(device), inputs_embeds[0, a_pos, :],
                self.asc_audio_anchor_rate, self.asc_audio_context_rate, self.asc_merge_g,
            )
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[0, a_pos[keep_local], :] = kept_embeds.to(inputs_embeds.dtype)

            drop_audio = torch.ones(A, dtype=torch.bool, device=device)
            drop_audio[keep_local] = False
            keep_seq[a_pos[drop_audio]] = False
            kept_audio_v = int(keep_local.numel())

        full_position_ids, _ = thinker.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=attention_mask,
            audio_seqlens=(feature_attention_mask.sum(dim=1)
                           if feature_attention_mask is not None else None),
            second_per_grids=inputs.get("video_second_per_grid"),
            use_audio_in_video=input_features is not None,
        )

        new_input_ids = input_ids[:, keep_seq]
        new_position_ids = full_position_ids[:, :, keep_seq].contiguous()
        new_embeds = inputs_embeds[:, keep_seq, :].clone()
        new_embeds[0, (new_input_ids[0] == vid).nonzero(as_tuple=True)[0], :] = pruned_video_embeds

        if do_audio and A > 0:
            stats = dict(self.last_prune_stats or {})
            stats["kept_audio_tokens"] = kept_audio_v
            stats["total_audio_tokens"] = A
            total_all = stats.get("total_video_tokens", 0) + A
            kept_all = stats.get("kept_video_tokens", 0) + kept_audio_v
            stats["overall_kept_ratio"] = (kept_all / total_all) if total_all else 1.0
            self.last_prune_stats = stats

        log.debug("ASC q=%.3f ar=%.3f cr=%.3f w=%.3f: video %d->%d, audio %d->%d; seq %d->%d",
                  self.prune_rate, self.asc_audio_anchor_rate, self.asc_audio_context_rate,
                  self.asc_audio_weight, total_v, kept_v, A, kept_audio_v,
                  L, new_input_ids.shape[1])

        return {
            "input_ids": new_input_ids,
            "inputs_embeds": new_embeds,
            "position_ids": new_position_ids,
            "attention_mask": torch.ones_like(new_input_ids),
            "deepstack_visual_embeds": pruned_deepstack,
            "visual_pos_masks": new_input_ids == vid,
        }

    # ---------------------------------------------------------------- generate
    @torch.inference_mode()
    def generate(self, inputs: ModelInputs, *, max_new_tokens: int = 16,
                 do_sample: bool = False, temperature: float = 0.0,
                 top_p: float = 1.0, **_) -> str:
        self.last_prune_stats = None
        if not self._asc_should_run(inputs):
            return super().generate(inputs, max_new_tokens=max_new_tokens)

        pruned = self._apply_asc(self._to_device(inputs))
        thinker_model = self.model.model
        lm_head = self.model.lm_head
        tok = self.processor.tokenizer

        with self._tok_guard():
            stop_ids = self._collect_stop_ids()

        out = thinker_model(
            inputs_embeds=pruned["inputs_embeds"],
            attention_mask=pruned["attention_mask"],
            position_ids=pruned["position_ids"],
            deepstack_visual_embeds=pruned["deepstack_visual_embeds"],
            visual_pos_masks=pruned["visual_pos_masks"],
            use_cache=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        next_id = sample_token(lm_head(out.last_hidden_state[:, -1, :]), do_sample, temperature)
        generated: list[int] = [int(next_id.item())]

        cur_input = next_id
        prefix_len = int(pruned["input_ids"].shape[1])
        cur_pos = prefix_len
        last_pos = pruned["position_ids"][:, :, -1:].clone()
        step_pos = 0

        while generated[-1] not in stop_ids and len(generated) < max_new_tokens:
            new_len = cur_input.shape[1]
            full_mask = torch.cat(
                [pruned["attention_mask"],
                 torch.ones((1, (cur_pos - prefix_len) + new_len),
                            dtype=pruned["attention_mask"].dtype, device=self.device)],
                dim=1,
            )
            cache_position = torch.arange(cur_pos, cur_pos + new_len,
                                          device=self.device, dtype=torch.long)
            offsets = torch.arange(1, new_len + 1, device=self.device, dtype=last_pos.dtype)

            hidden = thinker_model(
                input_ids=cur_input,
                attention_mask=full_mask,
                past_key_values=pkv,
                cache_position=cache_position,
                position_ids=last_pos + offsets.view(1, 1, -1) + step_pos,
                use_cache=True,
                return_dict=True,
            )
            next_id = sample_token(lm_head(hidden.last_hidden_state[:, -1, :]),
                                   do_sample, temperature)
            cur_pos += new_len
            step_pos += new_len
            generated.append(int(next_id.item()))
            cur_input = next_id

        with self._tok_guard():
            return self._strip_thinking(tok.decode(generated, skip_special_tokens=True).strip())
