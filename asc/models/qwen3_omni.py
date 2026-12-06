"""Qwen3-Omni Thinker loader for the reference ASC adapter."""

from transformers import Qwen3OmniMoeThinkerForConditionalGeneration

from .base import OmniModel, UNUSED_WEIGHTS, sample_token


class _Thinker(Qwen3OmniMoeThinkerForConditionalGeneration):
    _keys_to_ignore_on_load_unexpected = UNUSED_WEIGHTS


class Qwen3Omni(OmniModel):
    thinker_class = _Thinker
