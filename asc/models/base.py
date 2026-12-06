"""Checkpoint loading and inputs shared by the two reference ASC adapters."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from transformers import AutoConfig, AutoProcessor


@dataclass
class ModelInputs:
    data: dict

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def to(self, device, dtype):
        return ModelInputs({
            key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
            if isinstance(value, torch.Tensor) else value
            for key, value in self.data.items()
        })


class OmniModel:
    """Load only the text-generating Thinker and its audio/video encoders."""

    thinker_class = None

    def __init__(self, path: str, *, attn_impl: str = "sdpa", is_thinking: bool = False) -> None:
        self.path = path
        self.attn_impl = attn_impl
        self.is_thinking = is_thinking
        self.last_prune_stats = None

    def load(self, device: str, dtype: torch.dtype) -> None:
        config = AutoConfig.from_pretrained(self.path)
        self.model, info = self.thinker_class.from_pretrained(
            self.path, config=config.thinker_config, dtype=dtype,
            attn_implementation=self.attn_impl, use_safetensors=True, output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Incomplete Thinker weights: {info['missing_keys']} {info['mismatched_keys']}")
        self.model.eval().to(device)
        self.processor = AutoProcessor.from_pretrained(self.path)
        self.device, self.dtype = device, dtype

    def _tok_guard(self):
        return nullcontext()

    def _to_device(self, inputs: ModelInputs) -> ModelInputs:
        return inputs.to(self.device, self.dtype)

    def _collect_stop_ids(self) -> set[int]:
        tok = self.processor.tokenizer
        ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        return {value for value in ids if isinstance(value, int) and value >= 0}

    def _strip_thinking(self, text: str) -> str:
        marker = "\n response\n\n"
        return text.rsplit(marker, 1)[-1].strip() if self.is_thinking else text.strip()

    @torch.inference_mode()
    def generate(self, inputs: ModelInputs, *, max_new_tokens: int = 128,
                 do_sample: bool = False, temperature: float = 0.0, top_p: float = 1.0) -> str:
        moved = self._to_device(inputs)
        sampling = {"temperature": temperature, "top_p": top_p} if do_sample else {}
        generated = self.model.generate(
            **moved.data, use_audio_in_video=moved.get("input_features") is not None,
            max_new_tokens=max_new_tokens, do_sample=do_sample, **sampling,
        )
        answer = self.processor.batch_decode(generated[:, moved["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return self._strip_thinking(answer)


def sample_token(logits: torch.Tensor, do_sample: bool, temperature: float) -> torch.Tensor:
    if do_sample and temperature > 0:
        return torch.multinomial(torch.softmax(logits / temperature, dim=-1), num_samples=1)
    return logits.argmax(dim=-1, keepdim=True)


# The merged checkpoints also contain the speech output branch and may have an
# embedded copy of the frame embeddings. The ASC adapter loads the latter separately.
UNUSED_WEIGHTS = [r"^(?:talker|token2wav|code2wav)\.", r"^(?:thinker\.)?visual\.frame_embeddings\.weight$"]
