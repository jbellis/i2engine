# i2engine

High-throughput C++20/CUDA inference engine and OpenAI-compatible serving backend built specifically for `thinkingmachines/Inkling-2-Mini` at **100% native checkpoint precision** (NVFP4 MoE layers 0–19, MXFP8 MoE layers 20–23, BF16 dense/attention/KV/DSpark).

### Why i2engine

- **Up to 3× faster on real coding agent traces** — On 89 concurrent TB2.1 coding agents, `i2engine` reaches **`93.9 turns/min`** vs. stock vLLM's `31.8` (`TP=2+EP=2`) and `37.8` (`DP=2`) — **`1.76×` faster on identical 2× Blackwell GPUs**, **`2.5×–3.0×` faster using the full 4-GPU host**, with **`10×–24×` lower median TTFT** (`3.5 s` vs. `84–144 s`) and **`93.6%–95.3%` Turn 2+ cache hit rates**.
- **1.83× more KV cache per GPU** — Separates Inkling-2-Mini's 9 global-attention layers (paged `32`-token blocks) from its 42 local sliding-window attention (SWA) and short-convolution (SConv) rings (fixed `~185 MiB` tail snapshots), fitting **`511,968` KV tokens per 48 GB GPU** vs. stock vLLM's `280,051`.
- **Built-in 3-tier GPU → Host RAM → `O_DIRECT` SSD/NVMe cache** — Spills both global KV blocks and hybrid SWA/SConv tail snapshots asynchronously from VRAM to bounded host RAM (`--host-ram-gb`) and unlinked `O_DIRECT` NVMe/Optane slabs (`--disk-kv-dir`, zero page-cache / ZFS ARC bloat). Stock vLLM's built-in offloader is CPU-RAM-only (SSD offloading requires external plugins like LMCache) and gets `0` host hits on Inkling-2-Mini's hybrid state; `i2engine` sustains **`95.3%` Turn 2+ cache hits** across all **4,389 full TB2.1 turns (`179.5M` prompt tokens)** with flat `31.3 GiB` RSS.
- **High throughput *and* fast single-stream latency via DSpark** — CUDA-graphed DSpark speculative tree decoding averages **`~3.0` accepted tokens/step** with lossless FP32 Gumbel/top-p sampling, keeping single-thread agent turns fast (`~90–160 tok/s` per stream) while scaling to **`696 out tok/s`** and **`110k prompt tok/s`** across 89 concurrent agents.
- **Self-configuring for heterogeneous GPUs** — Automatically discovers visible `sm_80+` GPUs (`nvidia-smi` + `CUDA_VISIBLE_DEVICES`), mixes TP=1 large cards and TP=2 smaller pairs (e.g., `2× 48 GB Blackwell` + `20 GB 4000 Ada + 16 GB A4000`), adapts prefill/decode routing weights online from CUDA event timing, and graduates long-growing agents onto high-VRAM GPUs (`92–95%` utilization across all 4 cards).

![i2engine vs. stock vLLM benchmark comparison](docs/vs-vllm.svg)

---

## Benchmarks

All runs below use identical native `thinkingmachines/Inkling-2-Mini` weights (`inkling2` NVFP4/MXFP8/BF16, BF16 KV cache) and DSpark speculative decoding on the same host (`2×` RTX PRO 5000 Blackwell 48 GB, plus `1×` RTX 4000 Ada 20 GB and `1×` RTX A4000 16 GB for the 4-GPU heterogeneous rows). Stock vLLM is `0.35.0rc1.dev90+gc38b543e5` with DSpark-7 probabilistic drafting.

### 1. 89-Agent Multi-Turn Concurrent Serving (TB2.1 3-Turn Replay)

Workload: 89 concurrent coding/cyber agents replaying 3 turns each (266 requests, 7.06M prompt tokens, prompt lengths 1.6k–103.6k tokens, `max_completion_tokens=384`, `temperature=1.0`, 150 ms inter-turn think pause). Stock vLLM ran with `--gpu-memory-utilization 0.94`, `--max-model-len 131072`, and `enable_prefix_caching=True`; the CPU-offload row additionally enabled `--kv-offloading-size 32 --kv-offloading-backend native --max-num-batched-tokens 4096`. Every configuration completed 266/266 requests with 0 errors.

| Configuration | GPUs | Turns / min | Wall (s) | Output (tok/s) | Median TTFT | Turn 2+ Cache Hit | GPU KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM (`TP=2 + EP=2 + DSpark-7`) | 2× B5000 | 31.8 | 501.4 | 117.9 | 144.3 s | ≤8.4% *(5.8% all)* | 596k tok |
| Stock vLLM (`TP=2 + EP=2 + 32 GB CPU offload`) | 2× B5000 | 34.2 | 466.7 | 126.6 | 128.1 s | ≤8.3% *(5.7% all, 0 host)* | 360k tok + 32G CPU |
| Stock vLLM (`DP=2 + DSpark-7`) | 2× B5000 | 37.8 | 422.8 | 141.6 | 84.0 s | ≤7.9% *(5.4% all)* | 2× 280k tok |
| **i2engine** (`DP=2`, auto via `CUDA_VISIBLE_DEVICES`) | 2× B5000 | **66.6** *(1.76× vs DP=2)* | **239.8** | **247.1** *(1.74×)* | **8.5 s** *(9.9× lower)* | **86.6%** *(59.4% all)* | 2× 512k tok + RAM |
| **i2engine** (4-GPU hetero auto + Optane) | 2× B5000 + 4000 Ada + A4000 | **93.9** *(2.49× vs DP=2 / 2.95× vs TP=2)* | **169.9** | **346.3** *(2.45×)* | **3.5 s** *(24× lower)* | **93.6%** *(64.2% all)* | 2× 512k + 110k + RAM + NVMe |

*Note on Turn 2+ cache hit rates:* Turn 1 of every agent is cold (`2.21M` tokens across 89 agents; `4.84M` tokens on Turns 2–3), so Turn 2+ cache hit rate directly measures multi-turn prefix retention without diluting by cold starts. Stock vLLM `0.35.0rc1` does not populate per-request `cached_tokens` on Inkling-2-Mini; its values come from Prometheus `vllm:prefix_cache_hits_total` (`407k` / `404k` / `384k` tokens across all turns, mainly the shared ~1.5k system prompt) and are shown as Turn 2+ upper bounds (`total_hits / turn2_plus_prompt_tokens`). On `i2engine` 4-GPU, Turn 2+ hit **177/177** continuations (**0 eviction misses**).

### 2. Full 89-Agent TB2.1 Trajectory Run (4,389 Turns, 179.46M Prompt Tokens)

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

## Architecture Highlights

- **Native NVFP4 / MXFP8 Tensor Core MoE (`engine/src/kernels_moe.cu`)**: Pipelined `cp.async` double-buffered `mma.sync.aligned.m16n8k16` BF16 Tensor Core kernels that dequantize NVFP4 (layers 0–19) and MXFP8 (layers 20–23) weights on the fly directly against native BF16 activations (zero FP16 clamping), with deterministic zero-atomic P2P AllReduce for TP=2.
- **SM-Count-Driven Attention & Split-K (`engine/src/kernels_attn.cu`, `engine/src/model.cu`)**: Queries `cudaDevAttrMultiProcessorCount` per GPU to size global/local decode split-K grids, prefill delta split-K grids, and workspace budgets across Ampere, Ada, Hopper, and Blackwell cards.
- **DSpark Speculative Tree Decoding + Serving CUDA Graphs (`engine/src/dspark_kernels.cu`, `engine/src/model.cu`)**: Captures full decode steps (DSpark proposal, target verification, tree compaction, context update) into per-batch-size CUDA graphs with lossless vectorized FP32 Gumbel/top-p stochastic sampling.
- **Three-Tier GPU / Host RAM / NVMe-Optane Prefix Cache (`engine/src/kv_cache.cpp`, `engine/src/disk_kv.cpp`, `engine/src/server.cpp`)**: Separates paged 32-token global-attention **blocks** (`1.125 MiB` each, shared in an O(1)-hashed prefix tree) from constant-size local-SWA + SConv **tails** (`~185 MiB` per cached endpoint). Uses double-buffered pinned DMA staging + parallel host copy pool, superseded-first lineage tail eviction, epoch-cached warm-prefix admission, and unlinked `O_DIRECT` multi-threaded disk slabs with priority read queues.
- **Hardware-Driven Heterogeneous Serving & Adaptive Routing (`src/i2engine/serve.py`)**: Inspects visible GPUs (`nvidia-smi` + `CUDA_VISIBLE_DEVICES` ordinal remapping, excluding `< sm_80` cards), `/proc/meminfo`, and nested `/proc/self/cgroup` limits to plan TP=1/TP=2 replicas, batch sizes, host-RAM budgets, and disk slabs. Blends CUDA-event-timed per-phase prefill/decode rates with hardware priors, accounts for `max_batch` concurrency and VRAM-wave pressure, and graduates long-growing agents from small-VRAM replicas to larger ones.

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

Use `--host-ram-gb` to set a single total host-RAM cache cap across all replicas (replacing per-replica `--cpu-kv-gb` / `--cpu-tail-slots` math), and `--disk-kv-dir` / `--disk-kv-gb` to spill evicted KV blocks and tail snapshots to fast NVMe/Optane storage via unlinked `O_DIRECT` slabs (automatically capped at 75% of free space on the target filesystem; `--max-context` scales up to `511,968` tokens on 48 GB TP=1 GPUs):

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

# 89-concurrent-agent TB2.1 trace replay (use --turns-per-agent 0 --mode early for all 4,389 turns)
.venv/bin/python bench/bench_agents_89.py \
  --base-url http://127.0.0.1:8000/v1 --agents 89 --mode mixed --turns-per-agent 3

# TP=2 numerical parity check against vLLM reference outputs
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/i2m_engine \
  --model /path/to/Inkling-2-Mini \
  --mode tp2 --dev0 0 --dev1 1 --suite short --also-long0 --dump-out /tmp/out.json
.venv/bin/python bench/verify_outputs.py --ref bench/vllm_reference.json --cand /tmp/out.json
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
