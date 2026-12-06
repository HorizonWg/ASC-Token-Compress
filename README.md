# ASC-Token-Compress

**Anchor-Segment Consolidation for Token-Efficient Omni-Model Video Understanding** · AAAI 2027

Anchor-Segment Consolidation (ASC) compresses visual and audio tokens in Omni models to reduce the cost of long-video understanding. Cross-Modal Anchor Binding uses audio and visual saliency to determine video segment boundaries. ASC-ViT keeps anchor frames, applies Integrate-and-Trigger Pruning to non-anchor patches **before the vision encoder**, and jointly encodes the surviving patches within each segment. The audio stream is consolidated around its own salient token anchors.

![ASC framework overview showing pre-ViT patch pruning, segment-wide encoding, and audio token consolidation](assets/asc-framework.png)

## ⚡ Results

ASC retains **50% of visual tokens and 50% of audio tokens** in this comparison with the matched Full Tokens baseline. Latency was measured on a single NVIDIA H200 (141 GB).

| Backbone | Mean benchmark<br>score ↑ | ViT latency ↓ | GPU-only total TTFT ↓ | GPU-only<br>speedup ↑ |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Omni-7B | 51.3 → **51.7** | 939 → **423 ms** | 2,561 → **1,182 ms** | **2.17×** |
| Qwen3-Omni-30B-A3B | 56.3 → **56.4** | 318 → **174 ms** | 1,650 → **750 ms** | **2.20×** |

The mean uses the official scores on VideoMME, VideoMME v2, DailyOmni, WorldSense, and OmniVideoBench. TTFT is time to first token. GPU-only total TTFT starts from prepared inputs. On Qwen2.5-Omni-7B, **end-to-end TTFT**, including preprocessing and host-to-device transfer, falls from 3,247 to 1,868 ms (**1.74×**), and peak GPU memory falls from 28.9 to 22.1 GB.

## 🤗 Checkpoints

| Model ID | Weights |
| --- | --- |
| `HorizonWg/ASC-Qwen2.5-Omni-7B` | [Hugging Face](https://huggingface.co/HorizonWg/ASC-Qwen2.5-Omni-7B) |
| `HorizonWg/ASC-Qwen3-Omni-30B-A3B` | [Hugging Face](https://huggingface.co/HorizonWg/ASC-Qwen3-Omni-30B-A3B) |

## 🚀 Quickstart

Use Python 3.10 or later with the dependencies in [`requirements.txt`](requirements.txt), and make sure `ffmpeg` and `ffprobe` are on `PATH`. Run the script directly from the checkout.

```bash
python infer.py \
  --model HorizonWg/ASC-Qwen2.5-Omni-7B \
  --video example.mp4 \
  --question "What happens in this video?"
```

Switch `--model` to the Qwen3 model ID to use the larger checkpoint. You can also pass a local checkpoint directory containing the model shards, their index, the processor and tokenizer files, and the chat template. Keep `frame_embeddings.safetensors` if it is supplied separately from the shards.

The default backend is PyTorch SDPA with BF16. Use `--device cuda:0` to select a GPU or `--device cpu` for CPU inference. `--attention flash_attention_2` requires a compatible CUDA installation with FlashAttention 2.

| Option | Default | What it controls |
| --- | --- | --- |
| `--video-keep`, `--audio-keep` | `0.5`, `0.5` | Target token retention per modality. Frame anchors can affect the actual visual retention. |
| `--fps`, `--max-frames`, `--max-visual-tokens` | `2`, `256`, `320` | Frame sampling and the per-frame visual token budget before pruning. |
| `--max-new-tokens` | `128` | Maximum number of generated tokens. |
| `--no-audio` | Off | Use the visual stream alone. |
| `--json` | Off | Include token and segment counts in the output. |

Run `python infer.py --help` for all options.

## 📄 Citation

```bibtex
@inproceedings{wang2027asc,
  title = {Anchor-Segment Consolidation for Token-Efficient Omni-Model Video Understanding},
  author = {Wang, Han and Wu, Hao and Chai, Yajie and Yang, Fan and Wang, Yipu and Chen, Lifeng and Ma, Yidong and Xie, Feng-Long and Tang, Xu and Chen, Feilong and Yin, Dongshuo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
