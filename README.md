# i2engine

High-throughput C++20/CUDA inference engine and OpenAI-compatible serving backend for `thinkingmachines/Inkling-2-Mini` (100% native NVFP4/MXFP8/BF16 checkpoint precision, DSpark speculative tree decoding, 32-token paged global KV, 1056-slot local sliding-window rings, two-tier GPU/CPU prefix cache, continuous batching, and chunked prefill).

## Build

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
uv sync
```

By default, CMake targets Ampere/Ada/Hopper/Blackwell (`80;86;89;90;100;120a`). To speed up builds or target older CUDA toolkits, override with `-DCMAKE_CUDA_ARCHITECTURES="89;120a"` (use `120a` for Blackwell sm_120).

## Serve (OpenAI-Compatible HTTP/SSE)

By default, `.venv/bin/i2engine-serve` detects GPUs and plans heterogeneous replicas, with hardware-based starting weights that adapt to observed throughput. Use `--replicas "0|1,2"` to select replica device groups explicitly; hardware-based settings still apply, and explicit tuning flags override them. For a manually configured single engine, for example:

```bash
.venv/bin/i2engine-serve \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --devices 1,3 \
  --max-batch 24 --max-context 131072 \
  --prefill-chunk 2048 --gpu-mem-util 0.88 \
  --cpu-kv-gb 32 --cpu-tail-slots 128 --tree-size 5
```

Or run `python -m i2engine.serve ...`.

## Test & Benchmark

```bash
# Python formatter & OpenAI serving tests
.venv/bin/pytest tests/

# Offline TP=2 parity & throughput benchmark
CUDA_DEVICE_ORDER=PCI_BUS_ID ./engine/build/i2m_engine --mode tp2 --dev0 1 --dev1 3 --suite short --also-long0 --dump-out /tmp/out.json
python3 bench/verify_outputs.py --ref bench/vllm_reference.json --cand /tmp/out.json

# 89-concurrent-agent TB2.1 trace replay stress test
.venv/bin/python bench/bench_agents_89.py --base-url http://127.0.0.1:8000/v1 --agents 89 --mode mixed --turns-per-agent 3
```
