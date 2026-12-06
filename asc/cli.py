"""Command-line video question answering."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Anchor-Segment Consolidation on a local video.")
    parser.add_argument("--model", required=True, help="Extracted checkpoint directory or Hugging Face model ID")
    parser.add_argument("--video", required=True, help="Local video file")
    parser.add_argument("--question", required=True, help="Question about the video")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--attention", default="sdpa", choices=["sdpa", "flash_attention_2"])
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--max-visual-tokens", type=int, default=320, help="Maximum visual tokens per frame before pruning")
    parser.add_argument("--video-keep", type=float, default=0.5)
    parser.add_argument("--audio-keep", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-audio", action="store_true", help="Process frames without the audio track")
    parser.add_argument("--json", action="store_true", help="Print the answer and token counts as JSON")
    args = parser.parse_args()

    from .compression import Compression
    from .inference import ASCModel

    compression = Compression(video_keep=args.video_keep, audio_keep=args.audio_keep)
    model = ASCModel(args.model, device=args.device, attention=args.attention, compression=compression)
    answer = model.answer(
        args.video, args.question, fps=args.fps,
        max_frames=args.max_frames, max_visual_tokens=args.max_visual_tokens,
        max_new_tokens=args.max_new_tokens, audio=not args.no_audio,
    )
    print(json.dumps(asdict(answer), ensure_ascii=False) if args.json else answer.text)


if __name__ == "__main__":
    main()
