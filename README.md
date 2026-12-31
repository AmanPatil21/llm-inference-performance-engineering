# LLM Inference Performance Engineering

Benchmarking and profiling LLM inference using PyTorch, Hugging Face Transformers, and vLLM. The project explores prefill and decode bottlenecks, roofline analysis, GPU memory management, KV caching, and inference engine scalability.

## Results

| Metric | Result |
|---|---:|
| vLLM throughput over optimized HF | **2.07×** |
| vLLM TPOT reduction over optimized HF | **57.1%** |
| vLLM TTFT reduction over optimized HF | **32.2%** |
| HF additional peak memory reduction | **63.36%** |
| LM head operator speedup | **23.5×** |
| vLLM throughput scaling (B1 → B32) | **18.44×** |
| KV cache internal fragmentation | **0.1562%** |

Engine comparison results are measured at batch size 32, with 512 input tokens and 128 generated tokens.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct (1.54B parameters) |
| GPU | NVIDIA Tesla T4 |
| Precision | FP16 |
| Architecture | 28 layers, 12 attention heads, 2 KV heads (GQA) |
| Context lengths | 128, 512, 1024, 2048 |
| Batch sizes | 1, 2, 4, 8, 16, 32 |
| Output length | 128 tokens |
| Sampling | Greedy decoding |
| Benchmark runs | 3 warmup, 5 measured (median) |
| PyTorch | 2.11.0 (HF), 2.14.0 (vLLM) |
| Execution | Eager, CUDA graphs disabled |
| Prefix caching / quantization | Disabled |

Custom benchmarking pipelines measure TTFT, TPOT, aggregate output throughput, scaling efficiency, GPU memory, and KV cache occupancy. Performance and memory profiling are conducted separately.

## 1. Hugging Face Baseline

Implemented a manual inference loop separating prefill and autoregressive decoding, with CUDA synchronization, KV cache inspection, and per-token latency measurement.

### Roofline Analysis

| Metric | Value |
|---|---:|
| FP16 model weights | 2.875 GiB |
| KV cache per token | 28 KiB |
| KV cache at 2048 tokens (B1) | 56 MiB |
| GQA KV memory reduction over MHA | 83.33% |
| T4 FP16 peak compute | 65 TFLOPS |
| Memory bandwidth | 320 GB/s |
| Roofline ridge point | 203 FLOPs/byte |
| Idealized weight-read latency | 9.65 ms |

For a linear layer, weight-only arithmetic intensity scales approximately with batch size during decoding and with batch size × sequence length during prefill.

Single-request decode latency remains nearly constant across context lengths, consistent with weight-bandwidth-dominated execution. Batching increases weight reuse but introduces additional compute, activation memory, and KV cache traffic.

### LM Head Optimization

The baseline materializes vocabulary logits for every prompt token during prefill. Autoregressive generation requires only the final token's logits.

Using `logits_to_keep=1` removes redundant vocabulary projections without changing the transformer computation or KV cache.

**Batch size 32, context length 512:**

| Metric | Baseline | Optimized |
|---|---:|---:|
| Prefill logits memory | 4748 MiB | 9.27 MiB |
| Additional peak GPU memory | 5244 MiB | 1921.44 MiB |
| TTFT (ms) | 4614.23 | 4176.31 |
| TPOT (ms) | 120.85 | 121.14 |
| Throughput (tok/s) | 205.30 | 209.34 |

512× smaller logits tensor, 63.36% lower additional peak allocation, and 9.49% lower TTFT. Decode latency and KV cache size remain approximately unchanged.

### Operator Profiling

Used PyTorch Profiler to inspect CPU/CUDA execution, operator shapes, memory allocation, and estimated FLOPs.

**LM head projection at B4, context length 512:**

| Metric | Baseline | Optimized |
|---|---:|---:|
| Input shape | [2048, 1536] | [4, 1536] |
| Estimated FLOPs | 955.90 GFLOPs | 1.87 GFLOPs |
| Self GPU time | 53.50 ms | 2.27 ms |

The projection's weight-only arithmetic intensity decreases from approximately 2048 to 4 FLOPs/byte, shifting its predicted roofline regime from compute-bound toward memory-bound.

Dynamic KV cache concatenation was also identified as a potential source of redundant memory traffic during decoding.

## 2. vLLM Benchmarking

Benchmarked vLLM V1 using its Transformers modeling backend and Triton attention on the T4.

**Engine configuration:**

- Tensor parallel size: 1
- Maximum model length: 4096
- GPU memory utilization target: 0.85
- Maximum batched tokens: 8192
- KV block size: 64 tokens
- Chunked prefill enabled

Runtime instrumentation uses request-level timing, engine metrics, and NVML to track latency, throughput, cache occupancy, running/waiting requests, and preemptions.

### Context Scaling

Batch size 1, 128 generated tokens.

| Input tokens | HF TTFT (ms) | vLLM TTFT (ms) | HF TPOT (ms) | vLLM TPOT (ms) |
|---:|---:|---:|---:|---:|
| 128 | 50.50 | 86.98 | 42.69 | 42.19 |
| 512 | 125.27 | 111.27 | 43.08 | 42.20 |
| 1024 | 322.54 | 308.82 | 42.92 | 42.13 |
| 2048 | 889.91 | 905.43 | 43.23 | 42.21 |

Prefill latency increases with context length, while TPOT varies by less than 1.3% for both engines. vLLM provides only marginal single-request throughput improvements in this configuration.

### Batch Scaling

Context length 512, 128 generated tokens.

| Batch | HF (tok/s) | vLLM (tok/s) | Speedup | HF Efficiency | vLLM Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.73 | 23.49 | 1.03× | 100% | 100% |
| 2 | 44.15 | 45.33 | 1.03× | 97.15% | 96.48% |
| 4 | 83.00 | 87.00 | 1.05× | 91.31% | 92.59% |
| 8 | 150.03 | 161.32 | 1.08× | 82.53% | 85.84% |
| 16 | 183.29 | 276.34 | 1.51× | 50.41% | 73.52% |
| 32 | 205.61 | 433.27 | 2.11× | 28.27% | 57.64% |

Scaling efficiency is calculated as throughput(B) / (B × throughput(1)).

From B1 to B32, HF TPOT increases by 178.5%, compared with 23.8% for vLLM. The performance gap becomes substantial beyond batch size 8.

## 3. HF vs Optimized HF vs vLLM

Compared vLLM against both HF configurations to account for redundant LM head computation in the original baseline.

| Batch | Engine | TTFT (ms) | TPOT (ms) | Throughput (tok/s) |
|---:|---|---:|---:|---:|
| 4 | HF Baseline | 556.32 | 43.87 | 83.56 |
| 4 | HF Optimized | 498.70 | 44.32 | 83.62 |
| 4 | vLLM | 367.86 | 43.42 | 87.00 |
| 32 | HF Baseline | 4614.23 | 120.85 | 205.30 |
| 32 | HF Optimized | 4176.31 | 121.14 | 209.34 |
| 32 | vLLM | **2833.78** | **51.97** | **433.27** |

At B32, vLLM retains a **2.07× throughput advantage and 2.33× TPOT speedup** over optimized HF.

The LM head optimization reduces prefill latency but improves overall throughput by only 1.97%, since decoding dominates this workload (Amdahl's Law).

Block-based KV updates, attention execution, kernel efficiency, and scheduling are potential contributors to the remaining performance gap. Their individual effects have not yet been isolated.

## 4. KV Cache and Memory Management

Compared HF's dynamically growing KV tensors with vLLM's block-based allocation.

### Block Allocation

| Parameter | Value |
|---|---:|
| KV memory per token | 28 KiB |
| Tokens per block | 64 |
| Memory per block | 1.75 MiB |
| Configured GPU blocks | 4544 |
| Theoretical token capacity | 290,816 |
| Theoretical KV pool capacity | 7.77 GiB |

For B32 with 639 cached tokens per request:

| Metric | Value |
|---|---:|
| Logical KV payload (both engines) | 559.125 MiB |
| Required blocks | 320 |
| Block storage | 560 MiB |
| Internal fragmentation | 0.875 MiB (0.1562%) |
| Theoretical pool occupancy | 7.0423% |
| Observed peak occupancy | ~7.044% |

The observed occupancy closely matches the theoretical allocation model.

Fragmentation experiments across block boundaries show a sawtooth pattern, with up to 63 unused token slots per request under the simplified allocation model.

### Runtime Memory and Scheduling

| Metric | B1 | B32 |
|---|---:|---:|
| HF additional peak allocated memory | 164.13 MiB | 5244 MiB |
| vLLM device memory (NVML) | 12.52 GiB | 12.52 GiB |
| vLLM additional observed device memory | 0 MiB | 0 MiB |
| Theoretical KV pool occupancy | 0.2201% | 7.0423% |

HF's DynamicCache grows through tensor concatenation. vLLM assigns and releases blocks from a managed pool, avoiding repeated copies of the existing cache during growth.

Runtime monitoring captured stepwise KV block allocation, staged request admission, and waiting requests at B32, where the aggregate prompt length exceeds the configured 8192-token scheduling budget. No preemptions were observed.

Paged KV management does not reduce the logical KV payload. Its benefits lie in allocation flexibility, cache reuse, and reduced copying. Device memory reservation remains distinct from logical cache utilization.

## Limitations

- HF and vLLM use different PyTorch versions and timing boundaries.
- HF uses synchronized prefill/decode intervals; vLLM uses engine-level request timing and generation-call wall-clock throughput.
- HF memory is measured through the PyTorch allocator, while vLLM uses NVML. Absolute memory consumption is not directly comparable.
- NVML sampling may miss transient memory changes.
- Roofline analysis predicts bottlenecks; hardware-counter measurements are needed to confirm them.
- Current experiments use simultaneous offline batches, not asynchronous serving workloads.

Results are specific to the tested model, GPU, backend, and workload.

## Repository Structure

```text
llm-inference-performance-engineering/
├── HuggingFace_Baseline/
│   ├── HuggingFace_Baseline.ipynb
│   └── results/
├── vLLM_Benchmarking/
│   ├── vLLM_Benchmarking.ipynb
│   └── results/
├── Performance_Comparison/
│   ├── Performance_Comparison.ipynb
│   └── results/
└── README.md
```

Notebooks contain benchmark implementations, profiling traces and summaries, visualizations, and analysis. CSV files contain exported benchmark results.

## Roadmap

- [x] HF baseline, roofline analysis, and operator profiling
- [x] LM head optimization
- [x] vLLM context and batch scaling
- [x] KV block allocation and runtime occupancy analysis
- [x] Comparative inference engine benchmarking
- [ ] Continuous batching and concurrent serving
- [ ] Prefix caching and cache reuse
- [ ] Scheduler and chunked prefill experiments
- [ ] Cross-layer profiling and bottleneck investigation
- [ ] vLLM source-level investigation
- [ ] Performance regression testing

## References

- [JAX Scaling Book](https://jax-ml.github.io/scaling-book/)
- [Baseten Inference Handbook](https://www.baseten.co/inference-handbook/)
- [Anatomy of vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)
- [PagedAttention Paper](https://arxiv.org/abs/2309.06180)
- [vLLM Documentation](https://docs.vllm.ai/)
- [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)