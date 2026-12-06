"""Qwen2.5-Omni Thinker loader for the reference ASC adapter."""

from transformers import Qwen2_5OmniThinkerForConditionalGeneration

from .base import OmniModel, UNUSED_WEIGHTS, sample_token


class _Thinker(Qwen2_5OmniThinkerForConditionalGeneration):
    _keys_to_ignore_on_load_unexpected = UNUSED_WEIGHTS


class Qwen2_5Omni(OmniModel):
    thinker_class = _Thinker
