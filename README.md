# i2engine

High-throughput C++20/CUDA inference engine and OpenAI-compatible serving backend built specifically for `thinkingmachines/Inkling-2-Mini` at **native checkpoint weight precision** (NVFP4 MoE layers 0–19, MXFP8 MoE layers 20–23, BF16 dense weights & compute) with a **scale-free FP8-E4M3 KV cache**, **FP16 Tensor Core attention MMA** (FP32 accumulation), and **DFly2-KV speculative tree decoding**.

### Why i2engine

- **Up to 3.1× faster on real coding agent traces** — On 89 concurrent TB2.1 coding agents (3-turn replay), `i2engine` (FP8 KV + DFly2) reaches **`86.7 turns/min`** on identical 2× Blackwell GPUs (`2.29×` stock vLLM's `37.8` on DP=2) and **`98.6 turns/min`** using the full 4-GPU host (`2.61×` vs. DP=2 / `3.10×` vs. TP=2 `31.8`), with **`32×–56×` lower median TTFT** (`2.6 s` vs. `84–144 s`) and **`93.6%` Turn 2+ cache hit rates** (`0` CPU/disk restores).
- **4.4× more KV cache per GPU** — Separates Inkling-2-Mini's 8 target global-attention layers (paged `32`-token FP8-E4M3 blocks, `512 KiB` each — exact `8 × 64 KiB` ZFS alignment) from its 40 local sliding-window attention (SWA) and short-convolution (SConv) rings (fixed `~90–95 MiB` tail snapshots), fitting **`1,243,616` KV tokens per 48 GB GPU** at `max_batch=32` (`4.44×` stock vLLM's `280,051`, `2.43×` prior BF16 KV's `511,648`). Exploits Inkling's built-in K norm-clipping and V RMSNorm for provably overflow-free fixed power-of-2 scaling (`ΔNLL = -0.0020`, `mean_kl = 0.0034` vs. BF16), cutting 4-GPU peak-context wall time by **`16.5%`** vs. BF16 KV (`380.2 s → 317.6 s`, **`99.0 turns/min`**, **`478.3 out tok/s`**, **`0` Optane block restores** under a `32 GiB` host RAM cap).
- **Built-in 3-tier GPU → Host RAM → `O_DIRECT` SSD/NVMe cache** — Spills both global KV blocks and hybrid SWA/SConv tail snapshots asynchronously from VRAM to bounded host RAM (`--host-ram-gb`) and unlinked `O_DIRECT` NVMe/Optane slabs (`--disk-kv-dir`, zero page-cache / ZFS ARC bloat). Stock vLLM's built-in offloader is CPU-RAM-only (SSD offloading requires external plugins like LMCache) and gets `0` host hits on Inkling-2-Mini's hybrid state; `i2engine` sustains **`95.3%` Turn 2+ cache hits** across all **4,389 full TB2.1 turns (`179.5M` prompt tokens, BF16 KV)** with flat `31.3 GiB` RSS.
- **High throughput *and* fast single-stream latency via DFly2-KV** — DFly2 reads target L20/L22/L23 FP8 KV caches directly (eliminating the legacy 9th global and 41st/42nd local KV rings), combining FP16 Tensor Core MMA Stage B attention, FP8-E4M3 draft weights & shortlist LM head, and single-graph GPU stochastic tree verification (lossless FP32 Gumbel/top-p sampling). Single-Blackwell warm-prefix decode reaches **`176.8 tok/s`** (`B=1 @ 64k`), **`169.5 tok/s`** (`B=1 @ 128k`), **`137.3 tok/s`** (`B=1 @ 220k`), and scales to **`1,004.3 tok/s`** at **`B=24 @ 24k`** (`T=1.0`), while 4-GPU 89-agent peak-context serving hits **`478.3 out tok/s`** and **`73.7k prompt tok/s`**.
- **Self-configuring for heterogeneous GPUs** — Automatically discovers visible `sm_80+` GPUs (`nvidia-smi` + `CUDA_VISIBLE_DEVICES`), mixes TP=1 large cards (`max_batch=32` on 48 GB+) and TP=2 smaller pairs (e.g., `2× 48 GB Blackwell` + `20 GB 4000 Ada + 16 GB A4000`), adapts prefill/decode routing weights online from CUDA event timing, and keeps long prompts (`> 32k`) on high-VRAM replicas.

![i2engine vs. stock vLLM benchmark comparison](docs/vs-vllm.svg)

---

## Benchmarks

All runs below use identical native `thinkingmachines/Inkling-2-Mini` weights (`inkling2` NVFP4/MXFP8/BF16) on the same host (`2×` RTX PRO 5000 Blackwell 48 GB, plus `1×` RTX 4000 Ada 20 GB and `1×` RTX A4000 16 GB for the 4-GPU heterogeneous rows). Current `i2engine` uses **DFly2-KV** (`shisuiki/Inkling-2-Mini-DFly2`) + 8-layer FP8-E4M3 KV; prior `i2engine` rows and stock vLLM (`0.35.0rc1.dev90+gc38b543e5`) used DSpark speculative decoding.

### 1. DFly2-KV + Scale-Free FP8-E4M3 KV — 89-Agent Peak-Context Serving & LCHB Scaling

Workload: 89 concurrent TB2.1 coding agents replaying the final 6 consecutive turns of each trajectory, or all turns for shorter trajectories (`--mode peak --turns-per-agent 6`: 524 requests, `23.42M` prompt tokens, `150k–152k` completion tokens, `max_completion_tokens=384`, `--max-context 262144`) on the 4-GPU heterogeneous host under a bounded **`--host-ram-gb 32`** cap with Tier-3 Optane offload (`--disk-kv-gb 96`). All runs used the automatic replica planner:

| Metric | BF16 KV + DSpark (prior) | FP8 KV + DSpark (prior) | **FP8 KV + DFly2 (current)** | Delta vs. BF16 / FP8 DSpark |
|---|---:|---:|---:|---:|
| Completed Requests / Valid Tools | `524 / 524` (`0` err, `235/235`) | `524 / 524` (`0` err, `231/231`) | **`524 / 524`** (`0` err, `224/224`) | — |
| Auto-Planned Max Batch (`gpu-1` / `gpu-3` / `gpu-0,2`) | `24 / 24 / 10` | `24 / 24 / 18` | **`32 / 32 / 18`** | `+16` on Blackwells |
| Wall Time / Throughput | `380.22 s` · `82.69 turns/min` | `321.60 s` · `97.76 turns/min` | **`317.57 s` · `99.00 turns/min`** | **`+19.7%`** / **`+1.3%`** |
| Prompt / Output Throughput | `61,593` / `394.5 tok/s` | `72,820` / `473.5 tok/s` | **`73,743` / `478.3 tok/s`** | **`+21.2%`** / **`+1.0%`** out |
| Median TTFT | `3.96 s` | `3.28 s` | **`2.86 s`** | **`-27.8%`** / **`-12.7%`** |
| Turn 2+ Prefix Cache Hit Rate | `95.57%` (`80.56%` all) | `95.57%` (`80.56%` all) | **`95.57%`** (`80.56%` all) | identical |
| Total GPU KV Pool (4 GPUs) | `1.13M` tok (`2× 512k + 110k`) | `2.48M` tok (`2× 1,138k + 204k`) | **`2.74M` tok** (`2× 1,244k + 254k`) | **`2.42×`** / **`+10.5%`** |
| Tier-2 RAM Block Restores | `116,803` | `13,835` | **`15,917`** | **`-86.4%`** |
| Tier-3 Optane Block / Tail Restores | `61,175` / `7` | `0` / `0` | **`0` / `1`** | **`-100%`** blocks |
| Peak Process Memory (PSS / RSS) | `42.9 GiB` RSS | `32.5 GiB` RSS | **`32.9 GiB` PSS** | **`-10.0 GiB`** |
| Speculative Mean Accept Length | `3.018` | `2.989` | **`2.894`** | `-3.2%` |

*(In same-day head-to-head runs under identical host background load, FP8 KV + DFly2 outperformed FP8 KV + DSpark by **`+4.1%` output tok/s** and **`+4.5%` turns/min** — `478.3` vs. `459.6 tok/s`, `99.00` vs. `94.72 turns/min`, `0` vs. `1,480` disk block restores, `32.9` vs. `36.5 GiB` PSS.)*

- **Long-context quality parity (scale-free FP8 KV vs. BF16 KV)**:
  - **Held-out TB2.1 (`34k–114k` tokens, 200k vocab)**: `mean_kl = 0.00340` (`max_kl = 0.125`), **`ΔNLL = -0.0020`**, `98.34%` Top-1 agreement, **`100.0%` Top-5 agreement**.
  - **RULER retrieval (`64k` & `220k`)**: **`8/8` (`100%`)** exact at `64k` (matching BF16 `8/8`) and `6/8` exact at `220k` (BF16 `7/8`; remaining case hit the 1,024-token thinking cap mid-scan).
- **Single-Blackwell (`48 GB`) warm-prefix decode (FP8 KV + DFly2)**:
  - **Single-stream & mid-batch (`T=0`)**: **`176.8 tok/s`** (`B=1 @ 64k`, `+12.8%` vs. FP8 DSpark's `156.7`), **`169.5 tok/s`** (`B=1 @ 128k`, `+21.2%` vs. `139.9`), **`137.3 tok/s`** (`B=1 @ 220k`, `+16.8%` vs. `117.6`), **`423.6 tok/s`** (`B=4 @ 64k`, `+1.9%` vs. `415.7`), **`337.7–370.0 tok/s`** (`B=4 @ 100k`).
  - **High-batch stochastic LCHB (`T=1.0`, same-day head-to-head vs. FP8 DSpark)**: **`513.7 tok/s`** (`B=8 @ 45k`, vs. `502.7`), **`776.3 tok/s`** (`B=16 @ 32k`, vs. `763.4`), **`1,004.3 tok/s`** (`B=24 @ 24k`, **`+11.9%`** vs. `897.2`) — **`620.4 tok/s`** LCHB geomean across `B=4..24` (**`+6.3%`** vs. FP8 DSpark's `583.6`).

### 2. 89-Agent Multi-Turn Concurrent Serving vs. Stock vLLM (TB2.1 3-Turn Replay)

Workload: 89 concurrent coding/cyber agents replaying 3 turns each (266 requests, 7.06M prompt tokens, prompt lengths 1.6k–103.6k tokens, `max_completion_tokens=384`, `temperature=1.0`, 150 ms inter-turn think pause). Stock vLLM ran with BF16 KV, `--gpu-memory-utilization 0.94`, `--max-model-len 131072`, and `enable_prefix_caching=True`; the CPU-offload row additionally enabled `--kv-offloading-size 32 --kv-offloading-backend native --max-num-batched-tokens 4096`. Every configuration completed 266/266 requests with 0 errors.

| Configuration | GPUs | Turns / min | Wall (s) | Output (tok/s) | Median TTFT | Turn 2+ Cache Hit | GPU KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM (`TP=2 + EP=2 + DSpark-7`, BF16 KV) | 2× B5000 | 31.8 | 501.4 | 117.9 | 144.3 s | ≤8.4% *(5.8% all)* | 596k tok |
| Stock vLLM (`TP=2 + EP=2 + 32 GB CPU offload`, BF16 KV) | 2× B5000 | 34.2 | 466.7 | 126.6 | 128.1 s | ≤8.3% *(5.7% all, 0 host)* | 360k tok + 32G CPU |
| Stock vLLM (`DP=2 + DSpark-7`, BF16 KV) | 2× B5000 | 37.8 | 422.8 | 141.6 | 84.0 s | ≤7.9% *(5.4% all)* | 2× 280k tok |
| i2engine (`DP=2`, prior BF16 KV + DSpark) | 2× B5000 | 66.6 *(1.76×)* | 239.8 | 247.1 *(1.74×)* | 8.5 s *(9.9× lower)* | 86.6% *(59.4% all)* | 2× 512k tok + RAM |
| i2engine (4-GPU hetero, prior BF16 KV + DSpark) | 2× B5000 + 4000 Ada + A4000 | 93.9 *(2.49×)* | 169.9 | 346.3 *(2.45×)* | 3.5 s *(24× lower)* | 93.6% *(64.2% all)* | 2× 512k + 110k + RAM + NVMe |
| **i2engine** (`DP=2`, **FP8 KV + DFly2**) | 2× B5000 | **86.7** *(2.29× vs DP=2)* | **184.0** | **320.1** *(2.26×)* | **2.6 s** *(32× lower)* | **93.6%** *(64.2% all)* | 2× 1,244k tok + RAM |
| **i2engine** (4-GPU hetero, **FP8 KV + DFly2**) | 2× B5000 + 4000 Ada + A4000 | **98.6** *(2.61× vs DP=2 / 3.10× vs TP=2)* | **161.9** | **368.9** *(2.61×)* | **2.6 s** *(33× lower)* | **93.6%** *(64.2% all)* | 2× 1,244k + 254k + RAM + NVMe |

*Note on Turn 2+ cache hit rates:* Turn 1 of every agent is cold (`2.21M` tokens across 89 agents; `4.84M` tokens on Turns 2–3), so Turn 2+ cache hit rate directly measures multi-turn prefix retention without diluting by cold starts. Stock vLLM `0.35.0rc1` does not populate per-request `cached_tokens` on Inkling-2-Mini; its values come from Prometheus `vllm:prefix_cache_hits_total` (`407k` / `404k` / `384k` tokens across all turns, mainly the shared ~1.5k system prompt) and are shown as Turn 2+ upper bounds (`total_hits / turn2_plus_prompt_tokens`). On `i2engine` FP8 KV + DFly2 (both DP=2 and 4-GPU), Turn 2+ hit **177/177** continuations (**0 CPU/disk block restores**).

### 3. Full 89-Agent TB2.1 Trajectory Run (4,389 Turns, 179.46M Prompt Tokens, BF16 KV)

Full end-to-end replay of all 89 TB2.1 trajectories from Turn 0 to completion (`2–105` turns per agent, `4,389` turns total, prompt lengths `1.6k–119.6k` tokens, `max_completion_tokens=384`, `--max-context 262144`) on the 4-GPU host with bounded **`--host-ram-gb 24`** and Tier-3 Optane offloading (`--disk-kv-dir /mnt/optane/tmp --disk-kv-gb 160`, auto-capped to `153.4 GiB`, measured with prior BF16 KV):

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

- **Native NVFP4 / MXFP8 Tensor Core MoE (`engine/src/kernels_moe.cu`)**: Pipelined `cp.async` double-buffered `mma.sync.aligned.m16n8k16` BF16 Tensor Core kernels that dequantize NVFP4 (layers 0–19) and MXFP8 (layers 20–23) weights on the fly directly against native BF16 activations (zero FP16 clamping), with single-CTA fused routing up to `256` tokens (`2,048` routes) and deterministic zero-atomic P2P AllReduce for TP=2.
- **Scale-Free FP8-E4M3 KV Attention & Batch-Aware Split-K (`engine/src/kernels_attn.cu`, `engine/src/fp4_fp8_ptx.cuh`, `engine/src/model.cu`)**: Exploits Inkling-2-Mini's K L2-norm clipping ($\|K\|_2 \le 22.627$) and V RMSNorm ($\|V\|_2 = 11.314$) for provably overflow-free fixed power-of-2 FP8 scaling (`16×` K, `32×` V, zero scale tensors), using double-buffered 16-byte `cp.async.cg` staging across both global paged blocks and local sliding-window rings, direct `cvt.rn.f16x2.e4m3x2` FP16 Tensor Core MMA (with SM86 bitwise fallback), and batch-/SM-aware split-K sizing (`splits=1` direct BF16 local write at high batch) across Ampere, Ada, Hopper, and Blackwell cards.
- **DFly2-KV Speculative Tree Decoding & Single-Graph GPU Stochastic Verification (`engine/src/dfly2.cu`, `engine/src/tree_kernels.cu`, `engine/src/model.cu`)**: Drafts adaptive `K=6..8` token trees directly from target L20/L22/L23 FP8 KV caches with 2-warp FP16 Tensor Core MMA Stage B attention, FP8-E4M3 draft weights & TP=1 shortlist LM head, and fused SwiGLU amax quantization. Captures the entire TP=1 stochastic decode step (DFly2 tree draft, target forward, masked leaf-skipping LSE, tree walk, residual FP32 Gumbel sampling, hidden commit, and KV/ring compaction) into a single per-batch CUDA graph with lossless target distribution.
- **Three-Tier GPU / Host RAM / NVMe-Optane Prefix Cache (`engine/src/kv_cache.cpp`, `engine/src/disk_kv.cpp`, `engine/src/server.cpp`)**: Separates paged 32-token global-attention FP8 **blocks** (`512 KiB` / `0.5 MiB` each — exact `8 × 64 KiB` ZFS alignment, shared in an O(1)-hashed prefix tree) from constant-size 40-layer local-SWA (FP8) + SConv (BF16) **tails** (`~90 MiB` TP=1 / `~95 MiB` TP=2 per cached endpoint). Uses double-buffered pinned DMA staging + parallel host copy pool, superseded-first lineage tail eviction, epoch-cached warm-prefix admission, and unlinked `O_DIRECT` multi-threaded disk slabs with priority read queues.
- **Hardware-Driven Heterogeneous Serving & Adaptive Routing (`src/i2engine/serve.py`)**: Inspects visible GPUs (`nvidia-smi` + `CUDA_VISIBLE_DEVICES` ordinal remapping, excluding `< sm_80` cards), `/proc/meminfo`, and nested `/proc/self/cgroup` limits to plan TP=1/TP=2 replicas (`max_batch=32` on 48 GB+), host-RAM budgets, and disk slabs. Blends CUDA-event-timed per-phase prefill/decode rates with hardware priors, caps prompt length on small-KV replicas (`32k`), and graduates long-growing agents onto high-VRAM GPUs.

## Requirements

- Linux with NVIDIA CUDA GPU(s) of compute capability `>= 8.0` (Ampere, Ada, Hopper, or Blackwell):
  - **TP=1**: `>= 26 GB` VRAM (e.g. 32 GB RTX 5090, 48 GB Blackwell / L40S / A6000, 80 GB A100 / H100)
  - **TP=2**: `>= 14 GB` VRAM per card (e.g. 2× 16 GB A4000, 2× 24 GB 3090 / 4090, or mixed pairs)
- CUDA Toolkit (12.x / 13.x), CMake `>= 3.24`, Ninja, C++20 compiler
- Python `3.12–3.13` and `uv`
- Local copy of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- Local copy of [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2) (auto-discovered via `--draft-model-dir`, `DFLY2_MODEL_DIR`, `<model-dir>/dfly2`, or the Hugging Face cache; pass `--speculative none` to run without a draft model)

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

By default, `i2engine-serve` detects all visible `sm_80+` GPUs, plans TP=1 and TP=2 replicas, auto-discovers the DFly2 draft model, sizes GPU/CPU KV caches to fit VRAM and host RAM (respecting `/proc/meminfo` and nested cgroup limits), and adapts routing weights online:

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --draft-model-dir /path/to/Inkling-2-Mini-DFly2 \
  --host 0.0.0.0 --port 8000
```

`CUDA_VISIBLE_DEVICES` is respected automatically (for example, `CUDA_VISIBLE_DEVICES=1,3 .venv/bin/i2engine-serve --model-dir /path/to/Inkling-2-Mini`).

### Bounding Host RAM & Enabling Tier-3 NVMe / Optane Offload

Use `--host-ram-gb` to set a single total host-RAM cache cap across all replicas (replacing per-replica `--cpu-kv-gb` / `--cpu-tail-slots` math), and `--disk-kv-dir` / `--disk-kv-gb` to spill evicted KV blocks and tail snapshots to fast NVMe/Optane storage via unlinked `O_DIRECT` slabs (automatically capped at 75% of free space on the target filesystem; `--max-context` scales up to `1,243,616` tokens on 48 GB TP=1 GPUs). On ZFS, point `--disk-kv-dir` at a dedicated non-snapshotted dataset with `recordsize=64K` (exact `8 × 64 KiB` alignment for `512 KiB` FP8 blocks), `compression=off`, `primarycache=metadata`, `secondarycache=none`, `sync=disabled`, and a hard `quota`:

```bash
.venv/bin/i2engine-serve \
  --model-dir /path/to/Inkling-2-Mini \
  --max-context 262144 \
  --host-ram-gb 24 \
  --disk-kv-dir /mnt/optane/kv \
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
  --draft-model-dir /path/to/Inkling-2-Mini-DFly2 \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --devices 0,1 \
  --max-batch 24 --max-context 131072 \
  --prefill-chunk 2048 --gpu-mem-util 0.94 \
  --cpu-kv-gb 16 --cpu-tail-slots 128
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

# C++ KV cache, Optane/disk KV store, sampling math, IPC, DFly2, and MoE precision tests
./engine/build/test_kv_cache
./engine/build/test_disk_kv
./engine/build/test_sampling_math
./engine/build/test_server_ipc
./engine/build/test_dfly2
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
