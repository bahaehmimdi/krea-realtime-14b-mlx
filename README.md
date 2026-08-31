# krea-realtime-14b-mlx

Apple MLX port of **[krea/krea-realtime-video](https://huggingface.co/krea/krea-realtime-video)**
("Krea Realtime 14B", [Krea AI](https://www.krea.ai/blog/krea-realtime-14b)) —
a real-time, long-form, autoregressive text/video-to-video model distilled
from **Wan 2.1 14B** via **Self-Forcing**. Apache-2.0.

> **Status: scaffolding only.** No model code yet — this repo currently just
> pins the dependency plan and the porting notes below. See
> [`docs/PLAN.md`](docs/PLAN.md) for the porting strategy.

## What the upstream model is

- Base: Wan 2.1 14B text-to-video (bidirectional diffusion transformer).
- Distillation: [Self-Forcing](https://self-forcing.github.io/) converts the
  bidirectional diffusion model into a **causal / autoregressive** one —
  frames (or frame blocks) are generated one at a time conditioned on
  already-generated frames, instead of denoising the whole clip jointly.
- Long-form stability: **KV cache re-computation** + **attention biasing**
  reduce error accumulation over long autoregressive rollouts (this is the
  part that differs most from a stock Wan2.1 forward pass).
- Upstream reports 11 fps text-to-video at 4 inference steps on a B200.
  Supports video-to-video (webcam / canvas / streamed video) as well as T2V.
- License: Apache-2.0. Repo: [krea-ai/realtime-video](https://github.com/krea-ai/realtime-video).

## Why this should be cheap (same trick as `phantom-wan-mlx`)

Sibling project [`phantom-wan-mlx`](../phantom-wan-mlx) rides the **Wan2.1
substrate already published in `mlx-video`** (Blaizzy) —
`mlx_video.models.wan_2.WanModel` gives a working Wan2.1 DiT + 16-ch VAE +
umT5-XXL + 3D RoPE on Apple Silicon for free. Krea Realtime 14B is a
same-architecture Wan2.1-14B checkpoint, so the DiT/VAE/text-encoder
substrate should not need re-porting.

The **net-new surface** (mirroring how `phantom-wan-mlx` scoped its own
G1 reference-injection mechanism) is the Self-Forcing causal inference loop:

1. **Causal / block-wise denoising** — generate frame blocks sequentially
   conditioned on previously generated (clean) frames, instead of Wan2.1's
   whole-clip bidirectional denoise.
2. **KV cache re-computation** — periodically recompute cached
   key/value activations for already-generated frames to bound long-rollout
   drift.
3. **Attention biasing** — the positional/attention bias terms Self-Forcing
   adds on top of stock Wan2.1 attention.
4. **Streaming decode loop** — frame-by-frame (or block-by-block) VAE decode
   so a long rollout doesn't have to hold the whole latent sequence in RAM
   (same shape of problem `phantom-wan-mlx/streaming_decode.py` and
   `ltx-2-mlx`'s streaming VAE decode solve for their own models).

None of this is verified yet — it's a reading of the upstream
[Self-Forcing paper/repo](https://self-forcing.github.io/) and the Krea
blog post, not a confirmed diff against the actual `krea-realtime-video`
weights. First step is diffing the HF checkpoint's key names against
`mlx_video.models.wan_2.WanModel` to see how much is really stock Wan2.1.

## Target quantization

Initial target: **q4** (4-bit weight quantization), matching the pattern
used in `ltx-2-mlx` / `mlx-forge` (`nn.Linear` quantization inside
transformer blocks, non-quantizable layers — norms, embeddings, VAE — kept
at higher precision). 14B params at q4 is the size class that plausibly
fits comfortably in unified memory on a 32-64GB Mac for real-time-ish use;
bf16 (28GB+ for weights alone) is a stretch goal, not the first target.

## Repo layout (planned)

```
krea_realtime_14b_mlx/
├── model/            # DiT + causal/autoregressive extensions over mlx-video's WanModel
├── sampling.py        # Self-Forcing block-wise sampling loop
├── streaming_decode.py
├── config.py
└── pipeline_mlx.py
docs/
└── PLAN.md            # porting plan, open questions, checkpoint diffing notes
```

## Related

- [`phantom-wan-mlx`](../phantom-wan-mlx) — sibling Wan2.1-substrate MLX port (multi-subject S2V), same dependency on `mlx-video`.
- [`ltx-2-mlx`](../ltx-2-mlx) — sibling MLX video-model port (different base model, LTX-2), reference for streaming VAE decode + q4/q8 quantization conventions.
