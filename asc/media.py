"""Read a local video and its optional audio stream with FFmpeg."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
import torch


@dataclass(frozen=True)
class Video:
    frames: torch.Tensor
    fps: float
    audio: np.ndarray | None


def _capture(program: str, *arguments: str) -> bytes:
    try:
        result = subprocess.run([program, *arguments], capture_output=True, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"Install FFmpeg and make sure {program} is on PATH.") from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"{program} could not decode the input: {detail}") from error
    return result.stdout


def _frame_dimensions(width: int, height: int, unit: int, budget: int) -> tuple[int, int]:
    """Choose a merge-aligned frame size that fits the per-frame token budget."""
    aspect = width / height
    scale = min(1.0, (budget * unit**2 / (width * height)) ** 0.5)
    columns = max(1, round(width * scale / unit))
    rows = max(1, round(height * scale / unit))
    while columns * rows > budget:
        if rows == 1 or (columns > 1 and columns / rows > aspect):
            columns -= 1
        else:
            rows -= 1
    return columns * unit, rows * unit


def read_video(
    path: str | Path, *, fps: float, max_frames: int, spatial_unit: int, max_tokens: int, audio: bool,
) -> Video:
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a video file: {path}")

    info = json.loads(_capture("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)))
    stream = next((item for item in info["streams"] if item["codec_type"] == "video"
                   and not item.get("disposition", {}).get("attached_pic")), None)
    if stream is None:
        raise ValueError(f"No video stream found in {path.name}")

    duration = stream.get("duration") or info.get("format", {}).get("duration")
    duration = float(duration) if duration and duration != "N/A" else None
    if duration and duration > 0:
        fps = min(fps, max_frames / duration)
    width, height = stream["width"], stream["height"]
    rotation = next((item["rotation"] for item in stream.get("side_data_list", []) if "rotation" in item), 0)
    if round(rotation) % 180 == 90:
        width, height = height, width
    width, height = _frame_dimensions(width, height, spatial_unit, max_tokens)
    resize = f"scale={width}:{height}"
    command = ["-v", "error", "-nostdin", "-i", str(path), "-map", f"0:{stream['index']}"]
    output = ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    raw = _capture("ffmpeg", *command, "-vf", f"fps={fps:.12g},{resize}", "-frames:v", str(max_frames), *output)
    if not raw:
        raw = _capture("ffmpeg", *command, "-vf", resize, "-frames:v", "1", *output)
    if not raw or len(raw) % (width * height * 3):
        raise ValueError(f"No complete frames were decoded from {path.name}")
    frames = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, height, width, 3))

    waveform = None
    if audio and any(item["codec_type"] == "audio" for item in info["streams"]):
        audio_duration = duration or len(frames) / fps
        pcm = _capture(
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-vn",
            "-t", f"{audio_duration:.9f}", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        )
        if pcm:
            waveform = np.frombuffer(pcm, dtype="<f4").copy()
    return Video(frames, fps, waveform)
