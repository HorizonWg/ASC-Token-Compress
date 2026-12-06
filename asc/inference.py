"""Single-video access to the reference ASC inference adapters."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from huggingface_hub import snapshot_download
import torch

from .compression import Compression
from .media import read_video
from .models.base import ModelInputs
from .models.qwen2_5_omni_asc import Qwen2_5OmniASC
from .models.qwen3_omni_asc import Qwen3OmniASC


@dataclass(frozen=True)
class Answer:
    text: str
    video_tokens: int
    kept_video_tokens: int
    audio_tokens: int
    kept_audio_tokens: int
    segments: int


def _resolve_checkpoint(checkpoint: str) -> Path:
    directory = Path(checkpoint).expanduser()
    if directory.is_dir():
        return directory.resolve()
    return Path(snapshot_download(
        repo_id=checkpoint,
        allow_patterns=["*.safetensors", "*.safetensors.index.json", "*.json", "*.jinja", "*.model", "*.txt"],
    ))


class ASCModel:
    """Load a released checkpoint for single-video question answering."""

    def __init__(
        self, checkpoint: str, *, device: str = "auto", attention: str = "sdpa", compression: Compression | None = None,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if attention == "flash_attention_2" and torch.device(device).type != "cuda":
            raise ValueError("FlashAttention 2 requires a CUDA device.")
        directory = _resolve_checkpoint(checkpoint)
        config = json.loads((directory / "config.json").read_text())
        by_type = {"qwen2_5_omni": Qwen2_5OmniASC, "qwen3_omni_moe": Qwen3OmniASC}
        kind = config["model_type"]
        if kind not in by_type:
            raise ValueError(f"Unsupported checkpoint model type: {kind}")
        settings = compression or Compression()
        # The paper setting reserves 40% of original audio tokens as anchors
        # and a further 10% as context hosts. Keep that proportion when changing the rate.
        audio_keep = settings.audio_keep if settings.audio_keep < 1 else 0.0
        self.adapter = by_type[kind](
            str(directory), attn_impl=attention, prune_rate=1 - settings.video_keep,
            asc_adaptive_thr=2.0, asc_c_min=8.0, asc_window=2, asc_min_segment=4, asc_max_segment=16,
            asc_budget_cap_ratio=0.8, asc_audio_weight=0.5, asc_audio_anchor_rate=0.8 * audio_keep,
            asc_audio_context_rate=0.2 * audio_keep, asc_merge_g=3,
        )
        self.adapter.load(device, torch.bfloat16)
        self.qwen3 = kind == "qwen3_omni_moe"

    @torch.inference_mode()
    def answer(
        self, video: str | Path, question: str, *, fps: float = 2, max_frames: int = 256,
        max_visual_tokens: int = 320, max_new_tokens: int = 128, audio: bool = True,
    ) -> Answer:
        if not question.strip() or not math.isfinite(fps) or fps <= 0 or min(max_frames, max_visual_tokens, max_new_tokens) < 1:
            raise ValueError("Provide a question and positive fps, frame and token limits.")
        adapter = self.adapter
        processor = adapter.processor
        vision = adapter.model.visual
        media = read_video(
            video, fps=fps, max_frames=max_frames,
            spatial_unit=vision.patch_size * vision.spatial_merge_size, max_tokens=max_visual_tokens, audio=audio,
        )
        messages = [{"role": "user", "content": [
            {"type": "video", "video": str(video)}, {"type": "text", "text": question},
        ]}]
        if not self.qwen3:
            messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(
            text=text, videos=[media.frames.permute(0, 3, 1, 2)], audio=media.audio, return_tensors="pt",
            videos_kwargs={
                "do_sample_frames": False, "do_resize": False, "fps": media.fps,
                "use_audio_in_video": media.audio is not None,
                "position_id_per_seconds": adapter.model.config.position_id_per_seconds,
            },
            audio_kwargs={"truncation": False},
        )
        answer = adapter.generate(ModelInputs(dict(batch)), max_new_tokens=max_new_tokens)
        stats = adapter.last_prune_stats or {}
        video_token = processor.tokenizer.convert_tokens_to_ids(processor.video_token)
        audio_token = processor.tokenizer.convert_tokens_to_ids(processor.audio_token)
        video_tokens = int((batch["input_ids"] == video_token).sum().item())
        audio_tokens = int((batch["input_ids"] == audio_token).sum().item())
        return Answer(answer, video_tokens, stats.get("kept_video_tokens", video_tokens), audio_tokens,
                      stats.get("kept_audio_tokens", audio_tokens), len(stats.get("segment_lengths", [])))
