# Porting plan

## Status

Nothing ported yet. This is a research/scaffolding note, not a confirmed plan —
everything below needs verifying against the actual `krea/krea-realtime-video`
checkpoint before writing model code.

## Step 0 — confirm the substrate assumption

`phantom-wan-mlx` gets a working Wan2.1 DiT/VAE/umT5 for free from
`mlx_video.models.wan_2.WanModel`. Before writing any Krea-specific code:

1. Download `krea/krea-realtime-video` from HuggingFace, inspect its
   safetensors key names.
2. Diff those keys against `mlx_video.models.wan_2.WanModel`'s expected
   PyTorch state dict (same way `ltx-2-mlx`/`mlx-forge` diff upstream
   checkpoints against the MLX model definition).
3. Confirm: is this stock Wan2.1-14B block structure with a causal
   attention mask / extra bias terms bolted on, or does Self-Forcing
   distillation change block internals (e.g. new projection layers for
   attention biasing)? This determines whether step 1 below is "wrap
   WanModel" or "fork WanModel".

## Step 1 — causal / block-wise sampling loop

Reference: [Self-Forcing](https://self-forcing.github.io/) paper + the
`krea-ai/realtime-video` reference implementation
(https://github.com/krea-ai/realtime-video) — read the actual inference
loop there before implementing, don't guess the block size / conditioning
scheme from the blog post alone.

Open questions to resolve by reading krea-ai/realtime-video source:
- Frame block size (single frame vs. small block per autoregressive step).
- How conditioning frames are fed back in (raw pixels re-encoded through
  the VAE each step, or cached latents).
- Exact KV-cache re-computation schedule/trigger.
- Exact form of "attention biasing" (a learned bias added to attention
  logits? a position-dependent decay? needs checkpoint key inspection).

## Step 2 — streaming decode

Reuse the shape of `phantom-wan-mlx/streaming_decode.py` (or
`ltx-2-mlx`'s streaming VAE decode in `CLAUDE.md` — "Critical Rules" —
never materialize the whole clip in RAM) adapted to Krea's block-wise
generation: decode each newly generated block as soon as it's clean rather
than waiting for a fixed-length rollout to finish, since real-time /
long-form generation has no natural "whole clip" to wait for.

## Step 3 — quantization (q4 target)

Once a correct bf16/fp16 forward pass exists end-to-end:

- Mirror `ltx-2-mlx`'s quantization scope: quantize `nn.Linear` inside
  transformer blocks to q4 (group_size TBD — 64 is `ltx-2-mlx`'s default,
  verify what's actually stable here), keep norms/embeddings/VAE/text
  encoder at higher precision.
- 14B params at q4 → roughly ~7-8GB just for the transformer weights,
  which is the size class that makes this plausible for real-time-ish use
  on a 32-64GB Mac. Validate memory/latency before assuming this hits any
  particular fps target — upstream's 11fps number is on a B200, not
  Apple Silicon.

## Non-goals (for now)

- bf16 full-precision path is a stretch goal once q4 works, not the first
  milestone.
- Video-to-video / webcam / canvas streaming input (upstream supports it)
  is out of scope until basic T2V works.
