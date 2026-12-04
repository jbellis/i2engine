# i2engine

High-throughput C++20/CUDA inference engine and OpenAI-compatible serving backend built specifically for `thinkingmachines/Inkling-2-Mini`.

`i2engine` preserves **100% native checkpoint precision** (NVFP4 MoE layers 0–19, MXFP8 MoE layers 20–23, BF16 dense/attention/KV/DSpark) and pairs custom SM80–SM120a CUDA kernels with DSpark speculative tree decoding, a three-tier GPU / Host RAM / NVMe-Optane (`O_DIRECT`) hybrid prefix cache, and automatic heterogeneous multi-GPU routing.

## Comparison vs. Stock vLLM

![i2engine vs. stock vLLM benchmark comparison](docs/vs-vllm.svg)

All runs below use identical native `thinkingmachines/Inkling-2-Mini` weights (`inkling2` NVFP4/MXFP8/BF16, BF16 KV cache) and DSpark speculative decoding on the same host (2× RTX PRO 5000 Blackwell 48 GB, plus 1× RTX 4000 Ada 20 GB and 1× RTX A4000 16 GB for the 4-GPU heterogeneous row). Stock vLLM is `0.35.0rc1.dev90+gc38b543e5` with DSpark-7 probabilistic drafting.

### 1. 89-Agent Multi-Turn Concurrent Serving (TB2.1 3-Turn Replay)

Workload: 89 concurrent coding/cyber agents replaying 3 turns each (266 requests, 7.06M prompt tokens, prompt lengths 1.6k–103.6k tokens, `max_completion_tokens=384`, `temperature=1.0`, 150 ms inter-turn think pause). Stock vLLM ran with `--gpu-memory-utilization 0.94`, `--max-model-len 131072`, and automatic prefix caching enabled (`enable_prefix_caching=True`); the CPU-offload row additionally enabled `--kv-offloading-size 32 --kv-offloading-backend native --max-num-batched-tokens 4096`. Every configuration completed 266/266 requests with 0 errors.

| Configuration | GPUs | Turns / min | Wall (s) | Output (tok/s) | Median TTFT | Turn 2+ Cache Hit | GPU KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM (`TP=2 + EP=2 + DSpark-7`) | 2× B5000 | 31.8 | 501.4 | 117.9 | 144.3 s | ≤8.4% *(5.8% all)* | 596k tok |
| Stock vLLM (`TP=2 + EP=2 + 32 GB CPU offload`) | 2× B5000 | 34.2 | 466.7 | 126.6 | 128.1 s | ≤8.3% *(5.7% all, 0 host)* | 360k tok + 32G CPU |
| Stock vLLM (`DP=2 + DSpark-7`) | 2× B5000 | 37.8 | 422.8 | 141.6 | 84.0 s | ≤7.9% *(5.4% all)* | 2× 280k tok |
| **i2engine** (`DP=2`, auto via `CUDA_VISIBLE_DEVICES`) | 2× B5000 | **66.6** *(1.76× vs DP=2)* | **239.8** | **247.1** *(1.74×)* | **8.5 s** *(9.9× lower)* | **86.6%** *(59.4% all)* | 2× 512k tok + RAM |
| **i2engine** (4-GPU hetero auto + Optane) | 2× B5000 + 4000 Ada + A4000 | **93.9** *(2.49× vs DP=2)* | **169.9** | **346.3** *(2.45×)* | **3.5 s** *(24× lower)* | **93.6%** *(64.2% all)* | 2× 512k + 110k + RAM + NVMe |

*Note on Turn 2+ cache hit rates:* Turn 1 of every agent is cold (`2.21M` tokens across 89 agents; `4.84M` tokens on Turns 2–3), so Turn 2+ cache hit rate directly measures multi-turn prefix retention without diluting by cold starts. Stock vLLM `0.35.0rc1` does not populate per-request `cached_tokens` on Inkling-2-Mini; its values come from Prometheus `vllm:prefix_cache_hits_total` (`407k` / `404k` / `384k` tokens across all turns, mainly the shared ~1.5k system prompt) and are shown as generous Turn 2+ upper bounds (`total_hits / turn2_plus_prompt_tokens`).

*Why the large gap on multi-turn serving:*
1. **1.83× larger GPU KV capacity per card.** Stock vLLM's generic hybrid-model KV allocator adds padding across Inkling-2-Mini's mixed sliding-window attention (SWA), short-conv (SConv), and global-attention layers (warning of up to 350% KV memory waste), yielding `280,051` KV tokens per 48 GB GPU at `gpu_mem_util=0.94`. `i2engine` separates paged 32-token global KV blocks from compact 1056-slot local SWA/SConv rings, fitting `511,968` tokens on the exact same GPU.
2. **Three-tier GPU / Host RAM / NVMe hybrid prefix cache with warm-priority scheduling.** Under 89 concurrent agents, strict FIFO admission turns over vLLM's GPU KV pool ~4× between Turn 1 and Turn 2, and vLLM's native CPU KV offloader recorded `0` host cache hits on Inkling-2-Mini's hybrid SWA/SConv state. `i2engine` pins sessions to their cached replica, prioritizes warm continuations (with starvation bounds), and spills evicted global KV blocks and local/SConv tail snapshots asynchronously to host RAM and `O_DIRECT` NVMe/Optane slabs — achieving **177/177 Turn 2+ prefix hits (0 eviction misses, 93.6% token hit rate)**.
3. **Heterogeneous multi-GPU utilization.** `i2engine-serve` automatically pairs smaller secondary GPUs (`20 GB 4000 Ada + 16 GB A4000` as a TP=2 replica) alongside full-size TP=1 Blackwell replicas, balancing batch concurrency and VRAM pressure while graduating long-growing agents to high-VRAM cards.

### 2. Full 89-Agent TB2.1 Trajectory Run (4,389 Turns, 179.4M Prompt Tokens)

Full end-to-end replay of all 89 TB2.1 trajectories from Turn 0 to completion (`2–105` turns per agent, `4,389` turns total, prompt lengths `1.6k–119.6k` tokens, `max_completion_tokens=384`, `--max-context 262144`) on the 4-GPU host with bounded **`--host-ram-gb 24`** and Tier-3 Optane offloading (`--disk-kv-dir /mnt/optane/tmp --disk-kv-gb 160`, auto-capped to `153.4 GiB`):

| Metric | Full 4,389-Turn TB2.1 Result |
|---|---:|
| Completed / Failed / Preemptions / Leaks | **4,389 / 4,389** (`0` errors, `0` preemptions, `0` leaks) |
| Wall Time / Throughput | **1,636.2 s** (`27.3 min`) · **160.9 turns/min** |
| Prompt / Output Throughput | **109,679 prompt tok/s** (`179.46M` tok) · **695.9 out tok/s** (`1.14M` tok) |
| Prefix Cache Hit Rate | **95.33% Turn 2+** (**95.24% overall**; `170.91M / 179.46M` cached vs. `96.0%` theoretical max) |
| TTFT / Turn Latency | **2.01 s** median TTFT (`9.37 s` p90) · **8.52 s** median E2E (`19.2 s` p90) |
| Tier-2 RAM Restores (Peak RSS `31.3 GiB`) | **1,011,169 blocks (`1.14 TiB`) + 3,559 tails (`658 GiB`)** |
| Tier-3 Optane `O_DIRECT` Restores | **544,527 blocks (`612.6 GiB`, `17.4M` tok) + 664 tails (`123.5 GiB`)** |
| Replica Utilization (`gpu-1` / `gpu-3` / `gpu-0,2`) | **95.0% / 93.7% / 92.4%** busy across all 27.3 minutes |

### 3. Offline 8-Stream Batching (2× RTX PRO 5000 Blackwell)

Workload: 8 concurrent streams × 512 generated tokens (`bench/prompts_8.json`, greedy decoding, median of 3 timed iterations after warmup). Stock vLLM baselines are recorded in [bench/vllm_baseline.json](bench/vllm_baseline.json) (`max_model_len=5000`, `prefix_caching=False`, with vLLM TTFT estimated via separate one-token batch timing; `i2engine` measures prefill-to-first-token time directly in the run).

| Configuration | Suite | E2E (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---:|---:|---:|
| Stock vLLM (`DP=2 + DSpark-7`) | `short_ctx` | 868 | 887 | 110 |
| Stock vLLM (`TP=2 + EP=2 + DSpark-7`) | `short_ctx` | 1,098 | 1,139 | 141 |
| **i2engine** (`TP=2 + DSpark`) | `short_ctx` | **1,136** *(1,169 peak)* | **1,152** *(1,186 peak)* | **57** *(2.5× lower)* |
| Stock vLLM (`TP=2 + EP=2 + DSpark-7`) | `long_ctx` (~4k) | 783 | 1,150 | 1,674 |
| Stock vLLM (`DP=2 + DSpark-7`) | `long_ctx` (~4k) | 816 | 1,064 | 1,177 |
| **i2engine** (`TP=2 + DSpark, DP prefill`) | `long_ctx` (~4k) | **819** *(853 peak)* | **1,099** *(1,162 peak)* | **1,278** |

## Architecture Highlights

- **Native NVFP4 / MXFP8 Tensor Core MoE (`engine/src/kernels_moe.cu`)**: Pipelined `cp.async` double-buffered `mma.sync.aligned.m16n8k16` BF16 Tensor Core kernels that dequantize NVFP4 (layers 0–19) and MXFP8 (layers 20–23) weights on the fly directly against native BF16 activations (zero FP16 clamping), with deterministic zero-atomic P2P AllReduce for TP=2.
- **SM-Count-Driven Attention & Split-K (`engine/src/kernels_attn.cu`, `engine/src/model.cu`)**: Queries `cudaDevAttrMultiProcessorCount` per GPU to size global/local decode split-K grids, prefill delta split-K grids, and workspace budgets across Ampere, Ada, Hopper, and Blackwell cards.
- **DSpark Speculative Tree Decoding + Serving CUDA Graphs (`engine/src/dspark_kernels.cu`, `engine/src/model.cu`)**: Captures full decode steps (DSpark proposal, target verification, tree compaction, context update) into per-batch-size CUDA graphs with lossless vectorized FP32 Gumbel/top-p stochastic sampling.
- **Three-Tier GPU / Host RAM / NVMe-Optane Prefix Cache (`engine/src/kv_cache.cpp`, `engine/src/disk_kv.cpp`, `engine/src/server.cpp`)**: O(1) incremental 32-token prefix hashing with epoch-cached admission, double-buffered pinned DMA staging + parallel host copy pool, superseded-first lineage tail eviction, and unlinked `O_DIRECT` multi-threaded disk slabs with priority read queues (bypassing OS page cache and ZFS ARC so host RSS stays flat).
- **Hardware-Driven Heterogeneous Serving & Adaptive Routing (`src/i2engine/serve.py`)**: Inspects visible GPUs (`nvidia-smi` + `CUDA_VISIBLE_DEVICES` ordinal remapping, excluding `< sm_80` cards), `/proc/meminfo`, and nested `/proc/self/cgroup` limits to plan TP=1/TP=2 replicas, batch sizes, host-RAM budgets, and disk slabs. The router blends CUDA-event-timed per-phase prefill/decode rates with hardware priors, accounts for `max_batch` concurrency and VRAM-wave pressure, and graduates long-growing agents from small-VRAM replicas to larger ones.

## Requirements

- Linux with NVIDIA CUDA GPU(s) of compute capability `>= 8.0` (Ampere, Ada, Hopper, or Blackwell):
  - **TP=1**: `>= 26 GB` VRAM (e.g. 32 GB RTX 5090, 48 GB Blackwell / L40S / A6000, 80 GB A100 / H100)
  - **TP=2**: `>= 14 GB` VRAM per card (e.g. 2× 16 GB A4000, 2× 24 GB 3090 / 4090, or mixed pairs)
- CUDA Toolkit (12.x / 13.x), CMake `>= 3.24`, Ninja, C++20 compiler
- Python `3.12–3.13` and `uv`
- Local copy of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

## Build

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
uv sync
```

By default, CMake compiles for Ampere, Ada, Hopper, and Blackwell (`80;86;89;90;100;120a`). To speed up builds or match an older CUDA toolkit, pass your target architectures explicitly (use `120a` for Blackwell `sm_120`):

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="89;120a"
cmake --build engine/build -j
```

## Serve (OpenAI-Compatible HTTP/SSE)

### Automatic Heterogeneous Multi-GPU (Recommended)

By default, `i2engine-serve` detects all visible `sm_80+` GPUs, plans TP=1 and TP=2 replicas, sizes GPU/CPU KV caches to fit VRAM and host RAM (respecting `/proc/meminfo` and nested cgroup limits), and adapts routing weights online:

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --host 0.0.0.0 --port 8000
```

`CUDA_VISIBLE_DEVICES` is respected automatically (for example, `CUDA_VISIBLE_DEVICES=1,3 .venv/bin/i2engine-serve --model-dir /path/to/Inkling-2-Mini`).

### Bounding Host RAM & Enabling Tier-3 NVMe / Optane Offload

Use `--host-ram-gb` to set a single total host-RAM cache cap across all replicas (replacing per-replica `--cpu-kv-gb` / `--cpu-tail-slots` math), and `--disk-kv-dir` / `--disk-kv-gb` to spill evicted KV blocks and tail snapshots to fast NVMe/Optane storage via unlinked `O_DIRECT` slabs (automatically capped at 75% of free space on the target filesystem, and `--max-context` scales up to `511,968` tokens on 48 GB TP=1 GPUs):

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --max-context 262144 \
  --host-ram-gb 24 \
  --disk-kv-dir /mnt/optane/tmp \
  --disk-kv-gb 160 \
  --host 0.0.0.0 --port 8000
```

### Explicit Replica Groups

Use `--replicas` (`|` separates replicas, `,` joins a TP=2 pair) to control placement while keeping automatic per-replica sizing and adaptive weights; any explicit tuning flags (`--max-batch`, `--prefill-chunk`, `--cpu-kv-gb`, `--disk-tail-slots`, etc.) override the planner:

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --replicas "0|1,2" \
  --host 0.0.0.0 --port 8000
```

### Single Manually Configured Engine

Passing `--tp` or `--devices` directly launches a single engine replica:

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --devices 0,1 \
  --max-batch 24 --max-context 131072 \
  --prefill-chunk 2048 --gpu-mem-util 0.94 \
  --cpu-kv-gb 16 --cpu-tail-slots 128 --tree-size 5
```

### Endpoints

- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming SSE & non-streaming, Inkling `reasoning_content` / `reasoning_effort`, and structured `tool_calls`)
- `GET /v1/models` — Model list
- `GET /health` — Replica readiness, `max_context`, and aggregate `max_batch`
- `GET /metrics` — Live GPU/CPU/Disk KV cache counters (`disk_blocks_cached`, `disk_tails_cached`, `disk_block_restores`, `disk_tail_restores`, `disk_evictions`), prefix hit/miss stats, acceptance length, and per-replica adaptive weights (`prefill_weight`, `decode_weight`, `obs_prefill_tok_s`, `obs_decode_tok_s`)

## Test & Benchmark

```bash
# Python formatter, OpenAI serving, replica planner, and adaptive router tests
.venv/bin/pytest tests/

# C++ KV cache, Optane/disk KV store, sampling math, IPC, and MoE precision tests
./engine/build/test_kv_cache
./engine/build/test_disk_kv
./engine/build/test_sampling_math
./engine/build/test_server_ipc
.venv/bin/python engine/tests/test_moe_precision.py

# Offline TP=2 parity & throughput benchmark vs. vLLM reference outputs
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/i2m_engine \
  --model /path/to/Inkling-2-Mini \
  --mode tp2 --dev0 0 --dev1 1 --suite short --also-long0 --dump-out /tmp/out.json
.venv/bin/python bench/verify_outputs.py --ref bench/vllm_reference.json --cand /tmp/out.json

# 89-concurrent-agent TB2.1 trace replay (use --turns-per-agent 0 --mode early for all 4,389 turns)
.venv/bin/python bench/bench_agents_89.py \
  --base-url http://127.0.0.1:8000/v1 --agents 89 --mode mixed --turns-per-agent 3
```
