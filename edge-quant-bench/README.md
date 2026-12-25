# edge-quant-bench

A small, reproducible edge-ML compression pipeline: train a CNN in PyTorch, apply structured pruning, export to ONNX, quantize to INT8 with ONNX Runtime (dynamic and static), and benchmark size, accuracy and single-sample CPU latency.

## Run

```
pip install -r requirements.txt
python run_all.py
```

Everything is seeded, runs on CPU with 1 thread, and needs no downloads (the dataset ships with scikit-learn). It writes `results.json`, `results.md` and the models in `artifacts/`.

## Pipeline

1. Train a 3-conv CNN on 32x32 digits (scikit-learn digits, upscaled; 70/30 split, 540 test samples).
2. Structured pruning: remove 75% of the hidden units in the first dense layer by L1 norm, rebuild a smaller layer, fine-tune 8 epochs.
3. Export both models to ONNX (opset 17).
4. Quantize each to INT8: dynamic (weights only) and static (QDQ, 100 calibration samples).
5. Benchmark each model: file size, test accuracy, p50 and p95 latency over 2000 single-sample runs after 200 warm-up runs.

## Results

Environment: onnxruntime 1.29.0, torch 2.16.0+cu132, 1 CPU thread, cloud VM (not a phone).

| variant | size KB | size vs base | accuracy | p50 ms | p95 ms | speedup (p50) |
|---|---|---|---|---|---|---|
| base_fp32 | 4481.8 | 1.00x smaller | 98.33% | 0.3728 | 0.4401 | 1.00x |
| base_int8_dynamic | 1129.0 | 3.97x smaller | 98.33% | 1.926 | 2.4861 | 0.19x |
| base_int8_static | 1130.4 | 3.96x smaller | 98.33% | 0.2005 | 0.3106 | 1.86x |
| pruned_fp32 | 1393.3 | 3.22x smaller | 98.52% | 0.2121 | 0.2892 | 1.76x |
| pruned_int8_dynamic | 355.8 | 12.60x smaller | 98.52% | 1.6448 | 2.0548 | 0.23x |
| pruned_int8_static | 357.2 | 12.55x smaller | 98.52% | 0.1141 | 0.1934 | 3.27x |

Memory profiling is not reported: RSS deltas read 0.0 MB on this VM, so a real measurement needs the target device.

## Findings

- Static INT8 gives about 4x smaller files with no accuracy loss on this task, and is faster than FP32 on this CPU.
- Pruning the dense layer matters most here, since it holds most of the weights. Pruning plus static INT8 gave the smallest and fastest model, about 12.5x smaller and 3.3x faster at p50.
- Dynamic INT8 was slower than FP32 on conv layers. On this ONNX Runtime CPU build, dynamic quantization of convolutions falls back to slower kernels, so it suits dense and transformer models better than CNNs. This is a good reminder to measure on the target runtime.

## Limits

- Small dataset and small model. The accuracy numbers (about 98%) will not transfer to larger models, where quantization loss is real.
- Latency is from a server CPU, not a phone, MCU or Jetson. Next step is the same pipeline on Android with ONNX Runtime Mobile.
- Per-run latency varies a few percent between runs.

## Next steps

Quantization-aware training, INT4 weights, ExecuTorch and CoreML export, a speech model (keyword spotting), and an agent loop that proposes and tests optimizations automatically.
