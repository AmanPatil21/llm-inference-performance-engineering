# Hugging Face LLM Inference — Performance Benchmarking & Optimization

Performance engineering of Qwen2.5-1.5B-Instruct, focusing on prefill and decode efficiency, latency–throughput trade-offs, GPU memory consumption, and operator-level bottleneck analysis.

This project establishes a baseline for production inference benchmarking with vLLM.

## Experimental Setup

| Component | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct (1.54B parameters) |
| GPU | NVIDIA Tesla T4 |
| Precision | FP16 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| Input lengths | 128–2048 tokens |
| Batch sizes | 1–32 |
| Output length | 128 tokens per request |
| Benchmark methodology | 3 warmups, 5 measured runs, median results |

## Performance Analysis

- Implemented a manual autoregressive inference loop to independently measure TTFT, TPOT, ITL, throughput, and GPU memory.
- Analyzed prefill and decode using roofline modeling and shape-specific FLOPs calculations.
- Achieved **11.49× aggregate decode throughput** through static batching, scaling from 23.06 to 264.93 tokens/s.
- Observed near-linear throughput scaling up to batch size 8, with 96.05% scaling efficiency, followed by diminishing returns at larger batches.
- Validated GQA KV cache storage of **28 KiB/token**, an 83.33% theoretical reduction compared to equivalent multi-head attention.

## Optimization: Last-Token Vocabulary Projection

Eliminated redundant vocabulary projections during prefill using `logits_to_keep=1`, computing logits only for the final input position instead of the entire sequence.

```python
outputs = model(
    **inputs,
    use_cache=True,
    logits_to_keep=1
)
```

### Benchmark Results

Input length: 512 tokens.

| Metric | Batch Size 4 | Batch Size 32 |
|---|---:|---:|
| LM head FLOPs reduction | 512× | 512× |
| Logits memory reduction | 99.80% | 99.80% |
| Additional peak GPU memory reduction | 63.04% | 63.36% |
| TTFT reduction | 10.36% | 9.49% |
| Prefill throughput improvement | 11.55% | 10.49% |

At batch size 32, the optimization saves **3.24 GiB of additional peak GPU memory** while preserving KV cache size and maintaining comparable decode performance.

Numerical correctness was verified for the tested inputs, with zero absolute logit error and identical next-token predictions.

## GPU Profiling & Bottleneck Analysis

Used PyTorch Profiler to investigate CUDA kernel execution, operator memory allocation, matrix multiplication shapes, and computational complexity.

- **LM head:** Reduced reported Self GPU time from 53.50 ms to 2.27 ms — a **23.52× speedup** at batch size 4.
- **Prefill vs. decode:** Profiling results are consistent with the roofline-predicted transition from compute-bound prefill to memory-bound decode for Transformer linear projections.
- **Dynamic KV cache:** Identified concatenation overhead during decode. At batch size 4 and context length 512, appending 112 KiB of new KV data materializes approximately 56.11 MiB of expanded cache tensors.

These findings motivate block-based KV cache management and continuous batching in production inference engines.

## Repository Structure

```text
HuggingFace_Baseline/
├── HuggingFace_Baseline.ipynb
├── README.md
└── results/
    ├── hf_context_scaling_summary.csv
    ├── hf_batch_scaling_summary.csv
    ├── hf_b4_logits_optimization_summary.csv
    └── hf_b32_logits_optimization_summary.csv
```

The [notebook](./HuggingFace_Baseline.ipynb) contains the complete implementation, theoretical analysis, benchmark methodology, correctness checks, and detailed profiling results.

## Next Stage

Production inference performance engineering with vLLM, focusing on continuous batching, PagedAttention, prefix caching, chunked prefill, scheduling, and concurrent request serving.