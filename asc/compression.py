"""Public inference rate settings for the reference ASC adapters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Compression:
    video_keep: float = 0.5
    audio_keep: float = 0.5

    def __post_init__(self) -> None:
        if not all(0 < ratio <= 1 for ratio in (self.video_keep, self.audio_keep)):
            raise ValueError("Keep ratios must be in (0, 1].")
