# LLM Inference Performance Engineering

On an NVIDIA Tesla T4, vLLM and Hugging Face deliver similar throughput up to batch size 8. At batch size 32, vLLM delivers **2.07× the throughput of an optimized manual Hugging Face inference loop**.

This project investigates prefill and decode performance, GPU memory management, roofline analysis, KV caching, and inference engine scalability using controlled benchmarks and operator-level profiling.

## Results

| Metric | Result |
|---|---:|
| vLLM throughput over optimized manual HF | **2.07×** |
| vLLM TPOT reduction over optimized manual HF | **57.1%** |
| HF additional peak allocated memory reduction | **63.36%** |
| HF TTFT reduction using `logits_to_keep=1` | **9.49%** |
| vLLM throughput scaling (B1 → B32) | **18.44×** |
| KV cache internal fragmentation | **0.1562%** |

Engine comparison results correspond to batch size 32, 512 input tokens, and 128 generated tokens. Speedups represent the tested execution stacks rather than isolated engine optimizations.

### Throughput vs Batch Size

![Throughput Scaling](Performance_Comparison/results/throughput_vs_batch_size.png)

### Decode Latency vs Batch Size

![TPOT Scaling](Performance_Comparison/results/tpot_vs_batch_size.png)

Both plots compare vLLM against the original manual HF batch-scaling baseline. The optimized HF comparison is reported separately in Section 3.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct (1.54B parameters) |
| GPU | NVIDIA Tesla T4 (single GPU) |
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
| GQA KV memory reduction over equivalent MHA | 83.33% |
| T4 theoretical FP16 Tensor Core peak | 65 TFLOPS |
| Memory bandwidth | 320 GB/s |
| Roofline ridge point | 203 FLOPs/byte |
| Idealized weight-read latency | 9.65 ms |

For FP16 linear layers, weight-only arithmetic intensity scales approximately with batch size during decoding and batch size × sequence length during prefill.

Roofline analysis predicts memory-bound linear operations at low decode batch sizes. However, measured single-request TPOT (~43 ms) substantially exceeds the idealized weight-read latency (9.65 ms).

At B4, profiled weight multiplications account for approximately 15 ms of GPU operator time, compared with a measured TPOT of approximately 44 ms. Weight reads alone therefore do not explain the observed decode latency.

Kernel launch overhead, CPU dispatch, synchronization, achieved memory bandwidth, and non-matmul operations are potential contributors. Aggregate operator timings cannot directly account for the remaining wall-clock latency; further CPU/GPU timeline analysis is needed.

### LM Head Optimization

Identified redundant vocabulary projection in the manual inference loop, which materializes logits for every prompt token during prefill.

Evaluated Hugging Face's existing `logits_to_keep=1` option to compute only the final token's logits without changing transformer computation or KV cache contents. This optimization is already available in supported Hugging Face generation implementations.

**Batch size 32, context length 512:**

| Metric | Baseline | Optimized |
|---|---:|---:|
| Prefill logits memory | 4748 MiB | 9.27 MiB |
| Additional peak allocated memory | 5244 MiB | 1921.44 MiB |
| TTFT (ms) | 4614.23 | 4176.31 |
| TPOT (ms) | 120.85 | 121.14 |
| Throughput (tok/s) | 205.30 | 209.34 |

The optimization produces a 512× smaller logits tensor, 63.36% lower additional peak allocated memory, and 9.49% lower TTFT. Decode latency and KV cache size remain approximately unchanged.

### Operator Profiling

Used PyTorch Profiler to inspect CPU/CUDA execution, operator shapes, memory allocation, and estimated FLOPs.

**LM head projection at B4, context length 512:**

| Metric | Baseline | Optimized |
|---|---:|---:|
| Input shape | [2048, 1536] | [4, 1536] |
| Estimated FLOPs | 955.90 GFLOPs | 1.87 GFLOPs |
| Self GPU time | 53.50 ms | 2.27 ms |

The projection's weight-only arithmetic intensity decreases from approximately 2048 to 4 FLOPs/byte, shifting its predicted roofline regime from compute-bound toward memory-bound.

Despite a 23.5× operator-level speedup at B4, end-to-end throughput improves by only 1.97% at B32 because decoding dominates the workload.

Prefill accounts for approximately 23% of baseline B32 execution time. Amdahl's Law predicts an overall speedup of approximately 1.022× from the measured prefill improvement, close to the observed 1.020×.

Profiling also identified dynamic KV cache concatenation as a potential source of redundant memory traffic during decoding.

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

Prefill latency increases with context length, while TPOT varies by less than 1.3% for both engines.

vLLM provides marginal single-request throughput improvements in this configuration. Similar decode latency does not establish that both engines share the same bottleneck.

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

Scaling efficiency = throughput(B) / (B × throughput(1)).

From B1 to B32, HF TPOT increases by 178.5%, compared with 23.8% for vLLM. The performance gap becomes substantial beyond batch size 8.

## 3. HF vs Optimized HF vs vLLM

Compared vLLM against both manual HF configurations to account for redundant LM head computation in the original baseline.

| Batch | Engine | TTFT (ms) | TPOT (ms) | Throughput (tok/s) |
|---:|---|---:|---:|---:|
| 4 | HF Baseline | 556.32 | 43.87 | 83.56 |
| 4 | HF Optimized | 498.70 | 44.32 | 83.62 |
| 4 | vLLM | 367.86 | 43.42 | 87.00 |
| 32 | HF Baseline | 4614.23 | 120.85 | 205.30 |
| 32 | HF Optimized | 4176.31 | 121.14 | 209.34 |
| 32 | vLLM | **2833.78** | **51.97** | **433.27** |

At B32, vLLM achieves a **2.07× throughput advantage and 2.33× TPOT speedup** over optimized manual HF.

### TTFT Interpretation

HF reports batch-level TTFT, whereas vLLM reports mean request-level TTFT. The table uses medians across measured runs.

At B32, vLLM's mean request TTFT is 2.83 s compared with HF's batch TTFT of 4.18 s. This represents a 32.15% reduction in the reported statistic, not an equivalent improvement in tail latency.

Token-budget-constrained scheduling allows some requests to receive their first token earlier than others. Request-level latency distributions and pooled p95/p99 measurements are needed to evaluate serving latency more comprehensively.

### Performance Attribution

The measured speedup is an execution-stack comparison, not an isolated measurement of PagedAttention or continuous batching.

Potential contributors include:

- Block-based KV updates versus dynamic tensor concatenation.
- Differences in attention backends and kernel implementations.
- Request scheduling and execution orchestration.
- CPU dispatch and synchronization overhead.
- Differences in PyTorch versions.

vLLM's Triton attention backend is confirmed. HF's attention backend across benchmark configurations requires further verification.

Controlled ablations are needed to quantify the individual contributions.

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
| HF additional peak allocated memory (baseline) | 164.13 MiB | 5244 MiB |
| vLLM device memory (NVML) | 12.52 GiB | 12.52 GiB |
| vLLM additional observed device memory | 0 MiB | 0 MiB |
| Theoretical KV pool occupancy | 0.2201% | 7.0423% |

HF's tested DynamicCache implementation grows through tensor concatenation. vLLM assigns and releases blocks from a managed pool, avoiding repeated copies of the existing cache during growth.

Runtime monitoring captured stepwise KV block allocation and staged request admission at B32, where 16,384 aggregate prompt tokens exceed the configured 8192-token scheduling budget. No preemptions were observed.

Paged KV management does not reduce the logical KV payload. Its benefits lie in allocation flexibility, cache reuse, and reduced copying.

Stable NVML memory usage indicates that the tested workloads fit within existing device memory reservations; it does not imply the absence of internal tensor allocations.

## Limitations

- HF uses a manual inference loop rather than the fully optimized `generate()` execution path.
- HF and vLLM use different PyTorch versions and timing boundaries.
- HF uses synchronized prefill/decode intervals; vLLM uses engine-level request timing and generation-call wall-clock throughput.
- HF batch TTFT and vLLM mean request TTFT are not strictly equivalent latency statistics.
- HF memory is measured through the PyTorch allocator, while vLLM uses NVML. Absolute memory consumption is not directly comparable.
- NVML sampling may miss transient memory changes.
- Roofline predictions have not been validated using hardware performance counters.
- Attention backend, KV cache, scheduling, and CPU overhead contributions have not been isolated.
- Current experiments use simultaneous offline batches rather than asynchronous serving workloads.

Results are specific to the tested model, GPU, software stack, and workload.

## Repository Structure

```text
llm-inference-performance-engineering/
├── HuggingFace_Baseline/
│   ├── scripts/
│   └── results/
├── vLLM_Benchmarking/
│   ├── vLLM_Benchmarking.ipynb
│   └── results/
├── Performance_Comparison/
│   ├── Performance_Comparison.ipynb
│   └── results/
└── README.md
```

Notebooks contain benchmark implementations, profiler outputs, visualizations, and analysis. CSV files contain exported benchmark results.

## How to Run

The experiments were conducted on Kaggle using a single NVIDIA Tesla T4 with 16 GB nominal GPU memory. A comparable CUDA-capable GPU with sufficient memory and compatible software dependencies can also be used, although performance results will differ.

Run the notebooks in the following order:

1. [HuggingFace_Baseline.ipynb](HuggingFace_Baseline/scripts/huggingface-baseline.ipynb) — baseline inference, roofline analysis, context/batch scaling, LM head optimization, and profiling.
2. [vLLM_Benchmarking.ipynb](vLLM_Benchmarking/vllm-implementation.ipynb) — engine benchmarking, KV cache allocation, fragmentation, and runtime monitoring.
3. [Performance_Comparison.ipynb](Performance_Comparison/comparision.ipynb) — comparative analysis using exported benchmark CSVs.

Run the HF and vLLM notebooks in separate GPU environments to avoid dependency conflicts. Restart the vLLM notebook kernel after dependency installation if PyTorch is replaced.

Export the benchmark CSVs into their respective `results/` directories before running the comparison notebook.

The comparison notebook can also be executed directly using the existing CSV files without GPU access.

## Roadmap

- [x] HF baseline, roofline analysis, and operator profiling
- [x] LM head optimization evaluation
- [x] vLLM context and batch scaling
- [x] KV block allocation and runtime occupancy analysis
- [x] Comparative inference engine benchmarking
- [ ] Continuous batching, concurrent serving, and tail latency analysis
- [ ] Prefix caching and cache reuse
- [ ] Scheduler and chunked prefill experiments
- [ ] CPU/GPU timeline and hardware-counter analysis
- [ ] Attention backend and DynamicCache vs StaticCache ablations
- [ ] Synchronization overhead and optimized HF generation comparison
- [ ] vLLM source-level investigation
- [ ] Performance regression testing
