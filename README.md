# LLM Inference Performance Engineering

An experimental study of LLM inference performance, memory management, and online serving using PyTorch, Hugging Face Transformers, and vLLM.

The project investigates performance bottlenecks, throughput–latency trade-offs, KV cache management, and SLO-aware serving under different workloads.

## Key Results

- **2.07× higher throughput and 57.1% lower TPOT** with vLLM compared to an optimized Hugging Face baseline at batch size 32.
- **63.36% reduction in additional peak allocated GPU memory** by eliminating unnecessary prefill logits at batch size 32.
- **19.24× throughput scaling** from concurrency 1 to 32 using vLLM online serving.
- Benchmarked **2,304 online inference requests across 13 workload configurations**.
- Achieved **100% observed SLO attainment (TTFT ≤ 1 s, TPOT ≤ 60 ms)** at an offered load of 2 requests/sec.
- Identified different latency constraints under concurrency-controlled and arrival-rate-controlled workloads: **TTFT degradation under high closed-loop concurrency and TPOT degradation under increasing open-loop traffic**.
- Measured maximum aggregate output throughput of **656.19 tokens/sec**, with significant latency degradation under overload.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Parameters | 1.54B |
| GPU | NVIDIA Tesla T4 |
| Precision | FP16 |
| Inference engines | Hugging Face Transformers, vLLM |
| Attention | Hugging Face SDPA, vLLM Triton Attention |
| Tensor parallelism | 1 |
| Execution | Eager |
| Prefix caching | Disabled for vLLM |
| Benchmarking | PyTorch Profiler, NVML, vLLM Benchmark CLI |

All experiments use a single GPU.

## 1. Hugging Face Inference Baseline

Established a baseline using manual autoregressive generation with KV caching to independently measure prefill and decode performance.

### Performance Modeling

- Estimated model weight memory, KV cache growth, and arithmetic intensity.
- Analyzed compute and memory-bandwidth constraints using roofline modeling.
- Estimated an idealized weight-read latency of 9.65 ms on the T4, compared with approximately 43 ms measured TPOT at batch size 1.

The difference highlights the limitations of weight-only performance models, which exclude kernel execution inefficiencies, activation traffic, attention, and host-side overhead.

### Prefill Optimization

Autoregressive generation requires only the final input token's vocabulary logits during prefill. Evaluated the existing Hugging Face `logits_to_keep=1` option to eliminate unnecessary LM head computation.

Results at batch size 32 and input length 512:

| Metric | Baseline | Optimized |
|---|---:|---:|
| TTFT | 4614.23 ms | 4176.31 ms |
| Logits memory | 4748 MiB | 9.27 MiB |
| Additional peak allocated memory | 5244 MiB | 1921.44 MiB |
| Output throughput | 205.30 tok/s | 209.34 tok/s |

PyTorch profiling at batch size 4 showed that LM head self GPU execution time decreased by a factor of 23.52×.

The optimization primarily reduces prefill computation and memory consumption without changing KV cache capacity or substantially improving decode latency.

## 2. vLLM Performance Characterization

Evaluated vLLM against the Hugging Face baseline using matched model, precision, GPU, input lengths, and output lengths.

### Batch Scaling

Input length: 512 tokens. Output length: 128 tokens.

| Batch Size | HF (tok/s) | vLLM (tok/s) |
|---:|---:|---:|
| 1 | 22.73 | 23.49 |
| 2 | 44.15 | 45.33 |
| 4 | 83.00 | 87.00 |
| 8 | 150.03 | 161.32 |
| 16 | 183.29 | 276.34 |
| 32 | 205.61 | 433.27 |

![Batch Throughput](Performance_Comparison/results/throughput_vs_batch_size.png)

Both engines exhibit similar throughput at smaller batch sizes. vLLM demonstrates substantially better scaling at higher batch sizes.

### Comparison Against Optimized Hugging Face

Batch size 32:

| Metric | Optimized HF | vLLM |
|---|---:|---:|
| TTFT | 4176.31 ms | 2833.78 ms |
| TPOT | 121.14 ms | 51.97 ms |
| Output throughput | 209.34 tok/s | 433.27 tok/s |

These measurements demonstrate engine-level performance differences rather than isolating the contribution of any individual optimization.

### KV Cache and Memory Management

Analyzed grouped-query attention, block-based KV cache allocation, internal fragmentation, and runtime cache occupancy.

- KV cache growth: 28 KiB per cached token.
- vLLM block size: 64 tokens.
- Memory per block: 1.75 MiB.
- Theoretical occupied blocks at batch size 32: 320.
- Theoretical cache occupancy: 7.042%.
- Measured peak cache occupancy: approximately 7.044%.

The measured occupancy closely matches the theoretical block allocation model.

Unlike dynamically growing per-request caches, vLLM manages KV cache allocation through a shared block pool.

## 3. Online Serving and Continuous Batching

Deployed vLLM's OpenAI-compatible API server and used the official `vllm bench serve` CLI to evaluate concurrent requests, heterogeneous workloads, and traffic saturation.

Metrics:

- TTFT: Time to First Token.
- TPOT: Time per Output Token after the first token.
- ITL: Inter-Token Latency.
- Throughput: Completed requests or generated tokens per second.
- Goodput: Requests satisfying both latency SLOs per second.

Experimental SLOs: **TTFT ≤ 1000 ms and TPOT ≤ 60 ms.**

### Closed-Loop Concurrency Scaling

Evaluated six concurrency levels with 128 requests per configuration. The client maintains a bounded number of outstanding requests and submits new requests as previous requests complete.

| Concurrency | Output tok/s | P95 TTFT (ms) | P95 TPOT (ms) | SLO Attainment |
|---:|---:|---:|---:|---:|
| 1 | 23.60 | 121.65 | 42.90 | 100% |
| 2 | 45.38 | 252.59 | 44.14 | 100% |
| 4 | 88.43 | 473.43 | 45.09 | 100% |
| 8 | 165.24 | 846.23 | 47.46 | 100% |
| 16 | 279.55 | 1448.36 | 55.53 | 46.09% |
| 32 | 453.99 | 3083.52 | 67.12 | 0% |

![Concurrency Throughput](Continuous_Batching/results/plots/concurrency_throughput.png)

![Concurrency Goodput](Continuous_Batching/results/plots/concurrency_goodput.png)

Concurrency 32 achieves 19.24× aggregate throughput scaling, but no measured request satisfies both latency SLOs.

Concurrency 8 delivers the highest measured uniform closed-loop goodput while maintaining 100% SLO attainment.

### Heterogeneous Workloads

Compared fixed-length requests against variable-length requests at concurrency 8 and 32.

| Concurrency | Workload | Mean TTFT (ms) | P95 TTFT (ms) | SLO Attainment |
|---:|---|---:|---:|---:|
| 8 | Uniform | 587.80 | 846.23 | 100% |
| 8 | Heterogeneous | 223.98 | 385.93 | 100% |
| 32 | Uniform | 1406.81 | 3083.52 | 0% |
| 32 | Heterogeneous | 789.82 | 3569.85 | 22.66% |

Variable-length workloads exhibited 61.90% lower mean TTFT at concurrency 8 and 43.86% lower mean TTFT at concurrency 32.

However, at concurrency 32, P95 TTFT increased by 15.77%, demonstrating that improvements in average latency do not necessarily translate into improvements in tail latency.

Both workloads use continuous batching and have slightly different total token counts.

### Open-Loop Traffic Saturation

Evaluated Poisson request arrivals without a client-side concurrency limit, using 256 requests per configuration.

Unlike closed-loop workloads, requests arrive independently of previous request completions, allowing outstanding requests to accumulate under increasing load.

| Offered Rate (req/s) | Output tok/s | Goodput (req/s) | SLO Attainment |
|---:|---:|---:|---:|
| 0.5 | 63.35 | 0.495 | 100% |
| 1 | 125.41 | 0.980 | 100% |
| 2 | 245.80 | 1.920 | 100% |
| 4 | 472.26 | 0.562 | 15.23% |
| 8 | 656.19 | 0.000 | 0% |

![Request Rate Saturation](Continuous_Batching/results/plots/request_rate_saturation.png)

![SLO Attainment](Continuous_Batching/results/plots/request_rate_slo_attainment.png)

An offered load of 2 requests/sec delivers the highest measured open-loop goodput. At 8 requests/sec, mean end-to-end latency reaches 31.52 seconds. All requests complete, but none satisfy both latency SLOs.

### Which Latency Constraint Breaks First?

Closed-loop and open-loop workloads exhibit different dominant latency constraints as load increases.

| Metric | Closed-Loop C=16 | Open-Loop 4 req/s |
|---|---:|---:|
| Measured requests | 128 | 256 |
| Output throughput (tok/s) | 279.55 | 472.26 |
| Mean TTFT (ms) | 935.75 | 313.40 |
| P95 TTFT (ms) | 1448.36 | 546.90 |
| Mean TPOT (ms) | 50.25 | 67.23 |
| P95 TPOT (ms) | 55.53 | 77.51 |
| TTFT attainment (≤ 1 s) | 46.88% | 100% |
| TPOT attainment (≤ 60 ms) | 99.22% | 15.23% |
| Combined SLO attainment | 46.09% | 15.23% |
| Dominant SLO constraint | TTFT | TPOT |

**Closed-loop concurrency 16:** 127 of 128 requests satisfy the TPOT target, but only 60 satisfy the TTFT target. Time to first token becomes the primary SLO constraint.

**Open-loop 4 requests/sec:** All 256 requests satisfy the TTFT target, but only 39 satisfy the TPOT target. Decode latency becomes the primary SLO constraint.

Individual SLO attainment was calculated from detailed per-request benchmark results and cross-checked against the official vLLM goodput metrics.

These findings demonstrate that different traffic submission patterns can exhibit different latency constraints. SLO-aware capacity planning must therefore account for TTFT and TPOT independently rather than maximizing aggregate throughput alone.

Further scheduler and GPU profiling is required to isolate the underlying causes of these latency differences.

## Repository Structure

```text
.
├── HuggingFace_Baseline/
│   ├── HuggingFace_Baseline.ipynb
│   └── results/
├── vLLM_Benchmarking/
│   ├── vLLM_Benchmarking.ipynb
│   └── results/
├── Performance_Comparison/
│   ├── Performance_Comparison.ipynb
│   └── results/
├── Continuous_Batching/
│   ├── Continuous_Batching.ipynb
│   └── results/
│       ├── concurrency/
│       ├── mixed_workload/
│       ├── request_rate/
│       └── plots/
└── README.md
```

## Reproducing the Experiments

The notebooks contain environment setup, model configuration, benchmark commands, performance analysis, and visualization code.

Run the notebooks in the following order:

1. Hugging Face baseline
2. vLLM benchmarking
3. Performance comparison
4. Continuous batching and online serving

The online serving experiments use vLLM 0.36.0 and the official benchmarking CLI. Raw benchmark results, summary CSVs, and performance plots are included in the respective results directories.

## Limitations

- Experiments use a single T4 GPU and a 1.5B parameter model.
- Online serving results use synthetic workloads and one measured run per configuration.
- No controlled comparison against static batching was performed. The results characterize vLLM's behavior under load rather than isolate the performance contribution of continuous batching.
- CUDA Graphs, quantization, and distributed inference are not evaluated.
- Hugging Face and vLLM use different execution paths, software environments, and timing boundaries.
- PyTorch allocator measurements and NVML device-level memory measurements are not directly comparable.
- Reported operating points are specific to the tested workloads and SLOs, not general production capacity limits.

## Future Work

- Prefix caching and KV cache reuse.
- Scheduler and chunked prefill configuration analysis.
- CUDA Graphs and kernel-level profiling.
- Larger models, longer contexts, and modern GPU architectures.
- Repeated benchmarks and performance regression testing.

## References

- [How to Scale Your Model — JAX Scaling Book](https://jax-ml.github.io/scaling-book/)
- [Baseten Inference Handbook](https://www.baseten.co/inference-handbook/)
- [Anatomy of vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)
- [vLLM Documentation](https://docs.vllm.ai/)
- [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)