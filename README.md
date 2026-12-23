<div align="center">
<img src="assets/logos/logo.svg" alt="FastVideo" width="30%">

**Run, train, and speed up video generation models.**

[![PyPI](https://img.shields.io/pypi/v/fastvideo)](https://pypi.org/project/fastvideo/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-haoailab.com-356CFF)](https://haoailab.com/FastVideo/)
[![Slack](https://img.shields.io/badge/Slack-join-4A154B?logo=slack)](https://join.slack.com/t/fastvideo/shared_invite/zt-4heayzk81-lOkgpvJRoceuZjNP7pXxJA)

[Documentation](https://haoailab.com/FastVideo/) ·
[Quick start](https://haoailab.com/FastVideo/getting_started/quick_start/) ·
[Cookbook](https://haoailab.com/FastVideo/cookbook/) ·
[Fast models](https://haoailab.com/FastVideo/fast-models/)

<a href="https://haoailab.com/blogs/fasth3-rtx/"><img src="assets/images/fasth3-rtx5090-samples.webp" alt="Four FastH3 videos generated on one RTX 5090: a corgi weather presenter, a street-food vendor, a pirate with a parrot, and a DJ on a rooftop" width="640"></a>

<sub>FastH3 8-Step V2 (NVFP4) on one RTX 5090: 5-second 832×480 clips, shown here downscaled and without sound.<br>
The team measures 14.8 s per clip of this size on this card, audio included, on a warm server. <a href="https://haoailab.com/blogs/fasth3-rtx/">Method, and watch with sound</a>.</sub>
</div>

FastVideo is a framework for video diffusion models. It covers inference, data preprocessing, fine-tuning, and distillation. It is for:

- **People who generate video** on their own hardware, from one consumer GPU or a Mac to a multi-GPU server.
- **Developers who serve models**, through a Python API, a CLI, an [OpenAI-compatible HTTP server](https://haoailab.com/FastVideo/inference/cli/), or [ComfyUI nodes](comfyui/). For FastH3 serving, see also [UniServe](https://github.com/hao-ai-lab/uniserve), our preview serving engine.
- **Researchers who train and distill** video models into faster ones.

It runs text-to-video, image-to-video, video with synchronized audio, reference-conditioned video, and world models, across families such as Wan, HunyuanVideo, LTX-2, MiniMax-H3, Kandinsky, Cosmos, and PAN 2. The [support matrix](https://haoailab.com/FastVideo/inference/support_matrix/) lists every registered model.

## Quickstart

On Linux (or Windows WSL) with an NVIDIA GPU, Python 3.10–3.12, and CUDA 12.6 or 13.0:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate

# CUDA 12. Use cu130 on CUDA 13.
UV_TORCH_BACKEND=cu126 uv pip install fastvideo
```

Save this as `example.py` and run `python example.py`:

```python
from fastvideo import VideoGenerator


def main():
    generator = VideoGenerator.from_pretrained(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        num_gpus=1,
        text_encoder_cpu_offload=True,
    )
    generator.generate_video(
        "A raccoon peers through a field of sunflowers.",
        output_path="videos/",
        save_video=True,
    )


if __name__ == "__main__":
    main()
```

The first run downloads the model. The MP4 is written under `videos/`. For image-to-video, memory options, and troubleshooting, see the [inference quick start](https://haoailab.com/FastVideo/inference/inference_quick_start/).

**Newer models need a source install.** The PyPI release (0.2.1, August 2026) predates FastH3 V2, FastH3 Omni, FastH3 Trim, PAN 2, Kandinsky 6, and Pika H3 Flex:

```bash
git clone https://github.com/hao-ai-lab/FastVideo.git && cd FastVideo
UV_TORCH_BACKEND=cu126 uv pip install -e .
```

Follow your model's [cookbook](https://haoailab.com/FastVideo/cookbook/) page for its exact requirements; FastH3 recipes use CUDA 13 and extra dependencies. Other platforms have their own steps: [DGX Spark](https://haoailab.com/FastVideo/getting_started/installation/spark/), [Apple Silicon](https://haoailab.com/FastVideo/getting_started/installation/mlx/), [AMD ROCm](https://haoailab.com/FastVideo/getting_started/installation/amd/). A coding agent can do the install with this [prompt](https://haoailab.com/FastVideo/getting_started/installation/#install-with-an-ai-coding-agent).

## Recent news

- `2026/11/20`: [Dreamverse Harness](https://github.com/fastvideo-project/dreamverse-harness) released: open-source AI filmmaking on your own GPUs. ([blog](https://haoailab.com/blogs/dreamverse-harness/))
- `2026/11/10`: Day-0 support for [PAN 2](https://huggingface.co/IFM/PAN2), a world model from IFM. ([cookbook](https://haoailab.com/FastVideo/cookbook/pan/pan2/))
- `2026/10/21`: [FastH3 Omni](https://huggingface.co/FastVideo/FastVideo-FastH3-Omni-8-Step-V1) released: video with audio conditioned on image, video, and audio references. ([guide](https://haoailab.com/FastVideo/inference/fasth3_omniref/))
- `2026/10/06`: FastH3 V2 and FastH3 Trim run on one consumer GPU, a DGX Spark, or a Mac. ([blog](https://haoailab.com/blogs/fasth3-rtx/))

[All news](https://haoailab.com/FastVideo/news/)

## Fast models

Distilled and quantized checkpoints from the FastVideo team.

| Model | What it does | Get started |
| --- | --- | --- |
| **FastH3 8-Step V2** | MiniMax-H3 distilled to 8 steps: text or image to video with audio | [weights](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2) · [cookbook](https://haoailab.com/FastVideo/cookbook/minimax-h3/) · [collection](https://huggingface.co/collections/FastVideo/fasth3-v2) |
| **FastH3 Trim** (experimental) | A smaller, pruned FastH3 | [weights](https://huggingface.co/FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4) · [blog](https://haoailab.com/blogs/fasth3-rtx/) |
| **FastH3 Omni** | Reference-conditioned video with audio | [weights](https://huggingface.co/FastVideo/FastVideo-FastH3-Omni-8-Step-V1) · [guide](https://haoailab.com/FastVideo/inference/fasth3_omniref/) |
| **Pika H3 Flex** (quantized) | Pika's post-trained MiniMax-H3 with audio, in NVFP4 | [weights](https://huggingface.co/FastVideo/Pika-H3-Flex-NVFP4-QAD) · [guide](https://haoailab.com/FastVideo/inference/pika_h3_flex/) · [blog](https://haoailab.com/blogs/pika-h3-flex/) |
| **FastWan-QAD 1.3B** | Quantized text-to-video for RTX GPUs | [RTX 5090 (NVFP4)](https://huggingface.co/FastVideo/FastWan-QAD-1.3B) · [RTX 4090 (FP8)](https://huggingface.co/FastVideo/FastWan-QAD-FP8-1.3B) · [blog](https://haoailab.com/blogs/fastwan-qad/) |
| **FastWan** | Wan distilled to 3 steps (1.3B, 5B, 14B) | [collection](https://huggingface.co/collections/FastVideo/fastwan) · [cookbook](https://haoailab.com/FastVideo/cookbook/wan/) |
| **FastMetal** | Quantized Wan for Apple Silicon (1.3B, 5B, 14B) | [collection](https://huggingface.co/collections/FastVideo/fastmetal) · [MLX guide](https://haoailab.com/FastVideo/getting_started/installation/mlx/) |

## Supported hardware

| Hardware | Runtime | Guide |
| --- | --- | --- |
| NVIDIA GPUs with compute capability 7.0+, such as RTX 4090, RTX 5090, RTX PRO 6000, A100, and H100 | PyTorch + CUDA; Linux or Windows WSL | [install](https://haoailab.com/FastVideo/getting_started/installation/gpu/) |
| NVIDIA DGX Spark (GB10), one or two | PyTorch + CUDA 13 on ARM64 | [install](https://haoailab.com/FastVideo/getting_started/installation/spark/) |
| Apple Silicon, macOS 14+ | MLX | [install](https://haoailab.com/FastVideo/getting_started/installation/mlx/) |
| AMD GPUs | PyTorch + ROCm; not every model and kernel | [notes](https://haoailab.com/FastVideo/getting_started/installation/amd/) |

Memory needs differ by model and precision. Check the model's [cookbook](https://haoailab.com/FastVideo/cookbook/) page before you download.

**Measured FastH3 times** for a 5-second 832×480 clip with audio, end to end from prompt to MP4 on a warm server ([source and method](https://haoailab.com/blogs/fasth3-rtx/), October 2026):

| Hardware | FastH3 V2 | FastH3 Trim |
| --- | --- | --- |
| RTX PRO 6000 (96 GB, NVFP4) | 13.5 s | 12.0 s |
| RTX 5090 (32 GB, NVFP4) | 14.8 s | 13.4 s |
| RTX 4090 (24 GB, FP8) | 54.6 s | 43.9 s |
| DGX Spark (128 GB unified, NVFP4) | 141.4 s | 125.8 s |
| Mac M4 Max (36 GB unified, INT6) | not reported | 925.2 s |

For FastWan-QAD 1.3B, the team reports [1.8 s for a 5-second 480p video on one RTX 5090](https://haoailab.com/blogs/fastwan-qad/).

## Training and distillation

- **Fine-tuning:** full and LoRA [fine-tuning](https://haoailab.com/FastVideo/training/finetune/), with [data preprocessing](https://haoailab.com/FastVideo/training/data_preprocess/) for video, image, and text.
- **Distillation:** [DMD2 step distillation](https://haoailab.com/FastVideo/distillation/dmd/), [AnyFlow](https://haoailab.com/FastVideo/distillation/anyflow/), and causal distillation through Self-Forcing.
- **Sparse distillation:** joint [Video Sparse Attention](https://arxiv.org/abs/2505.13389) and DMD. The team reports [more than 50× faster denoising on one H200](https://haoailab.com/blogs/fastvideo_post_training/) (denoising time only).
- **Quantization-aware training:** [Attn-QAT](https://haoailab.com/FastVideo/training/attn_qat/).
- **Scale:** FSDP2, sequence parallelism, and selective activation checkpointing.

Start with the [training overview](https://haoailab.com/FastVideo/training/overview/). New training work uses the modular, YAML-driven trainer in [`fastvideo/train/`](fastvideo/train/README.md), with configs in [`examples/train/`](examples/train/). Recipes for the shipped models are in [`examples/training/`](examples/training/) and [`examples/distill/`](examples/distill/).

## Awesome work using FastVideo or our research projects

- [Dreamverse Harness](https://github.com/fastvideo-project/dreamverse-harness): Agent-driven AI filmmaking that renders through a FastVideo server.
- [FastVideo Apps](https://github.com/fastvideo-project/fastvideo-apps): Dreamverse, FastVideo Studio, Infinite Livestream, and a performance dashboard.
- [SGLang](https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen): SGLang's diffusion inference functionality is based on a fork of FastVideo on Sept. 24, 2025.
- [DanceGRPO](https://github.com/XueZeyue/DanceGRPO): A unified framework to adapt Group Relative Policy Optimization (GRPO) to visual generation paradigms. Code based on FastVideo.
- [SRPO](https://github.com/Tencent-Hunyuan/SRPO): A method to directly align the full diffusion trajectory with fine-grained human preference. Code based on FastVideo.
- [DCM](https://github.com/Vchitect/DCM): Dual-expert consistency model for efficient and high-quality video generation. Code based on FastVideo.
- [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay): An action-conditioned world model trained using FastVideo framework.
- [Hunyuan Video 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5): A leading lightweight video generation model, where they proposed SSTA based on Sliding Tile Attention.
- [Kandinsky-5.0](https://github.com/kandinskylab/kandinsky-5): A family of diffusion models for video & image generation, where their NABLA attention includes a Sliding Tile Attention branch.
- [LongCat Video](https://github.com/meituan-longcat/LongCat-Video): A foundational video generation model with 13.6B parameters with block-sparse attention similar to Video Sparse Attention.

## Contributing

Fixes, model ports, performance work, tests, and docs are welcome.

- **People:** start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [developer guide](https://haoailab.com/FastVideo/contributing/overview/). The [2026 Q3 roadmap](https://github.com/hao-ai-lab/FastVideo/issues/1603) shows what is planned, and the [design overview](https://haoailab.com/FastVideo/design/overview/) explains how the code fits together.
- **Coding agents:** read [AGENTS.md](AGENTS.md) and the `AGENTS.md` nearest the code you edit, then check [`.agents/skills/`](.agents/skills/). To add a model, follow the [coding agent guide](https://haoailab.com/FastVideo/contributing/coding_agents/).

## Community

- [Slack](https://join.slack.com/t/fastvideo/shared_invite/zt-4heayzk81-lOkgpvJRoceuZjNP7pXxJA) for questions and discussion
- [WeChat group](https://github.com/hao-ai-lab/FastVideo/discussions/1097)
- [Weekly community sync](https://github.com/hao-ai-lab/FastVideo/discussions/982), open to everyone
- [GitHub Discussions](https://github.com/hao-ai-lab/FastVideo/discussions) for questions and ideas, and [issues](https://github.com/hao-ai-lab/FastVideo/issues) for bugs and feature requests

## Acknowledgement

We learned the design and reused code from the following projects: [Wan-Video](https://github.com/Wan-Video), [ThunderKittens](https://github.com/HazyResearch/ThunderKittens), [DMD2](https://github.com/tianweiy/DMD2), [diffusers](https://github.com/huggingface/diffusers), [xDiT](https://github.com/xdit-project/xDiT), [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang). We thank [MBZUAI](https://ifm.mbzuai.ac.ae/), [Anyscale](https://www.anyscale.com/), and [GMI Cloud](https://www.gmicloud.ai/) for their support throughout this project.

## Citation

If you find FastVideo useful, please consider citing our research work:

```bibtex
@article{zhang2025vsa,
  title={Vsa: Faster video diffusion with trainable sparse attention},
  author={Zhang, Peiyuan and Chen, Yongqi and Huang, Haofeng and Lin, Will and Liu, Zhengzhong and Stoica, Ion and Xing, Eric and Zhang, Hao},
  journal={arXiv preprint arXiv:2505.13389},
  year={2025}
}

@article{zhang2025fast,
  title={Fast video generation with sliding tile attention},
  author={Zhang, Peiyuan and Chen, Yongqi and Su, Runlong and Ding, Hangliang and Stoica, Ion and Liu, Zhengzhong and Zhang, Hao},
  journal={arXiv preprint arXiv:2502.04507},
  year={2025}
}
```
