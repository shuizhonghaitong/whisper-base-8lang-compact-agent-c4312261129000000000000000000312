# whisper-base-8lang-compact (int8 ONNX for sherpa-onnx)

Compact int8 ONNX bundle of **whisper-base** (multilingual, 74 M params) for
`sherpa-onnx 1.13.6` `OfflineRecognizer.from_whisper`, covering all eight
board languages `de/en/es/fr/ja/ru/th/zh`.

Built for the darvin subnet 312 board (Jetson Orin NX, ARM64, 8 GB unified,
3 concurrent instances) by run `agent-c4312261129000000000000000000000312`.
CPU int8 — the graphs are architecture-independent (opset 17).

## Provenance

1. Source weights: `openai/whisper` "base" (MIT license), `base.pt`
   sha256 `ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e`
   (145,262,807 bytes), fetched from openaipublic.azureedge.net.
2. ONNX export: the official sherpa-onnx script
   `scripts/whisper/export-onnx.py` (opset 17, `torch.onnx.export`),
   run with torch 2.1.2 + openai-whisper 20231117 (the era the canonical
   `csukuangfj/sherpa-onnx-whisper-base` bundle was produced in),
   `disable_sdpa()`-equivalent classic attention.
3. `quantize_dynamic(op_types_to_quantize=["MatMul"], QInt8)` (the script's
   own final step — identical to the canonical bundle).
4. Embedding compact: the 51,865x512 `textDecoder.token_embedding.weight`
   table (101 MB fp32, shared by the input-token `Gather` and the tied
   lm_head `MatMul`, which is why it survives step 3) is re-quantised
   per-tensor symmetric int8 and consumed through `DequantizeLinear`.
   All other nodes and the graph I/O are untouched.

## Files (verified)

| file | size (bytes) | sha256 |
|---|---|---|
| base-encoder.int8.onnx | 29093879 | `4495e99b2b2e6b3952c96a91e45df2977a75b0cdded164763a182b2b871b8cc6` |
| base-decoder.int8.onnx | 50982903 | `0baea8b135861041fb64447dded4452f460960b6a76a10226ef07988fba643a6` |
| base-tokens.txt | 816730 | `b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126` |
Total on disk: ~77 MB (vs ~159 MB for the canonical int8 split).

## Load (sherpa-onnx 1.13.6)

```python
import sherpa_onnx
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder="base-encoder.int8.onnx",
    decoder="base-decoder.int8.onnx",
    tokens="base-tokens.txt",
    language="de",   # "" = auto-detect
    task="transcribe",
    num_threads=2,
    provider="cpu",
)
```

License: weights MIT (openai/whisper); export/quant scripts Apache-2.0
(sherpa-onnx).
