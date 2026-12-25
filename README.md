# Edge_Quant_Bench
Edge ML compression pipeline: train a CNN in PyTorch, prune it, export to ONNX, quantize to INT8 with ONNX Runtime, and benchmark size, accuracy and latency. Gets a 12.5x smaller, 3.3x faster model with no accuracy loss on a small digits task.
