#!/usr/bin/env python3
"""Generate deterministic 8-prompt benchmark suites for Inkling-2-Mini.

Renders prompts using Inkling2's exact native chat encoding so both vLLM
and the custom Rust/C++ inference engine run on identical input token IDs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MODEL_DIR = Path("/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini")
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "bench" / "prompts_8.json"

SHORT_PROMPTS = [
    (
        "rust_spsc",
        "Design a wait-free single-producer single-consumer (SPSC) bounded ring buffer in Rust "
        "using atomic acquire/release memory ordering, cache-line padding to prevent false sharing, "
        "and cached head/tail indices. Derive every memory ordering requirement formally, explain "
        "what breaks if any ordering is relaxed to Relaxed, and provide a complete idiomatic "
        "implementation with unit tests including Loom concurrency verification.",
    ),
    (
        "combinatorics",
        "Let n >= 3 be an integer. A regular n-gon has its vertices colored with k colors such that "
        "no three vertices forming an isosceles triangle have the same color. Determine the minimum "
        "number of colors k(n) for n = 5, 6, 7, 8, 9, 12, and prove asymptotic upper and lower bounds "
        "for general n. Show all casework carefully without skipping intermediate lemmas.",
    ),
    (
        "linux_uring",
        "Explain the architecture of Linux io_uring submission and completion queues, registered "
        "buffers, multishot accept/recv, and provided buffer rings (IORING_REGISTER_PBUF_RING). "
        "Then diagnose three subtle production bugs that happen when porting a high-throughput "
        "epoll-based HTTP/2 proxy to io_uring (including CQE overflow, short reads/writes with "
        "SQE linking, and buffer lifecycle races on cancellation), giving concrete C fixes for each.",
    ),
    (
        "btree_latch",
        "Compare Lehman-Yao B-link trees, optimistic lock coupling (OLC) with version counters, and "
        "epoch-based reclamation for concurrent in-memory B+trees. Write out the exact pseudocode "
        "for concurrent search, insert with upward split, and range scan under OLC, proving deadlock "
        "freedom and explaining how torn reads of key arrays are prevented on x86-64 vs ARM64.",
    ),
    (
        "cuda_gemm",
        "Walk through writing a high-performance tiled FP16/BF16 GEMM kernel for NVIDIA GPUs from "
        "first principles: global-to-shared async copy (cp.async / TMA), shared memory swizzling "
        "to eliminate 32-way bank conflicts, warp-level MMA tile layout (mma.sync / wgmma), software "
        "pipelining across K-tiles, and epilogue fusion. Compute exact register and shared-memory "
        "budgets for a 128x128x64 CTA tile.",
    ),
    (
        "raft_safety",
        "Analyze five subtle failure modes in Raft consensus implementations: (1) committing entries "
        "from previous terms without the Figure 8 check, (2) linearizable reads without ReadIndex "
        "or leases during network partitions, (3) single-server membership change overlap bug, "
        "(4) log compaction / InstallSnapshot race with AppendEntries, and (5) disruptive servers "
        "without PreVote. For each, construct a minimal counterexample trace and specify the exact fix.",
    ),
    (
        "ssa_regalloc",
        "Describe Cytron et al.'s algorithm for SSA construction using dominance frontiers, followed "
        "by Braun et al.'s direct-from-AST SSA construction, and then explain how graph-coloring "
        "(Chaitin-Briggs / Iterated Register Coalescing) and linear-scan register allocators handle "
        "phi-node destruction, critical edges, and the lost-copy / swap problems.",
    ),
    (
        "pde_options",
        "Derive the Black-Scholes PDE for a European and American put option, transform it into the "
        "heat equation in log-spot coordinates, and analyze the stability and convergence of explicit "
        "Euler, implicit Euler, Crank-Nicolson, and Rannacher time-stepping with projected SOR for "
        "the free boundary. Include von Neumann stability analysis and Python/NumPy reference code.",
    ),
]


def load_repo_sources() -> list[tuple[str, str]]:
    src_dir = REPO_ROOT / "src" / "i2m_simple"
    files = sorted(src_dir.glob("*.py"))
    return [(f.name, f.read_text(encoding="utf-8")) for f in files if f.stat().st_size > 500]


def main() -> None:
    from transformers import AutoTokenizer
    from vllm.renderers.inkling_encoding import (
        OPTIONAL_SPECIAL_TOKENS,
        SPECIAL_TOKEN_SPELLINGS,
        render_inkling2_messages,
    )

    hf_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    vocab = hf_tok.get_vocab()
    special_ids: dict[str, int] = {}
    for token, spellings in SPECIAL_TOKEN_SPELLINGS.items():
        for sp in spellings:
            if sp in vocab:
                special_ids[token] = vocab[sp]
                break
        else:
            if token not in OPTIONAL_SPECIAL_TOKENS:
                raise RuntimeError(f"Missing special token {token}")

    class Adapter:
        def encode_text(self, text: str) -> list[int]:
            return hf_tok.encode(text, add_special_tokens=False)

        def encode_special(self, token: str) -> int:
            return special_ids[token]

    tok = Adapter()

    short_suite = []
    for pid, user_text in SHORT_PROMPTS:
        messages = [
            {"role": "system", "content": "You are an expert computer scientist and mathematician. Provide thorough, rigorous, self-contained answers."},
            {"role": "user", "content": user_text},
        ]
        token_ids = render_inkling2_messages(
            messages,
            tok,
            reasoning_effort=0.9,
        )
        short_suite.append(
            {
                "id": pid,
                "messages": messages,
                "token_ids": token_ids,
                "prompt_len": len(token_ids),
            }
        )

    # Build ~4096-token prompts using distinct source files + distinct tasks
    repo_files = load_repo_sources()
    long_suite = []
    for idx, (pid, user_text) in enumerate(SHORT_PROMPTS):
        fname, fcontent = repo_files[idx % len(repo_files)]
        # Build context of roughly ~3800-4200 tokens by slicing/combining distinct files
        ctx_parts = [f"### File: {fname}\n```python\n{fcontent}\n```"]
        j = 1
        while True:
            cand_user = (
                f"Below is code from a Python repository. Read it carefully, then answer both:\n"
                f"Part A: Identify all concurrency, resource-cleanup, and error-handling edge cases in `{fname}`.\n"
                f"Part B: {user_text}\n\n"
                + "\n\n".join(ctx_parts)
            )
            messages = [
                {"role": "system", "content": "You are a senior systems engineer doing a deep code audit and design review."},
                {"role": "user", "content": cand_user},
            ]
            token_ids = render_inkling2_messages(
                messages,
                tok,
                reasoning_effort=0.9,
            )
            if len(token_ids) >= 3800 or j >= len(repo_files):
                # Trim cleanly if way over 4400
                if len(token_ids) > 4300:
                    # Truncate user text to land near ~4096 tokens
                    ratio = 4050 / len(token_ids)
                    cand_user = cand_user[: int(len(cand_user) * ratio)]
                    messages[1]["content"] = cand_user
                    token_ids = render_inkling2_messages(
                        messages, tok, reasoning_effort=0.9
                    )
                break
            fn2, fc2 = repo_files[(idx + j) % len(repo_files)]
            ctx_parts.append(f"### File: {fn2}\n```python\n{fc2}\n```")
            j += 1

        long_suite.append(
            {
                "id": f"long_{pid}",
                "messages": messages,
                "token_ids": token_ids,
                "prompt_len": len(token_ids),
            }
        )

    out = {
        "model": str(MODEL_DIR),
        "eos_token_id": hf_tok.eos_token_id,
        "short_ctx": short_suite,
        "long_ctx": long_suite,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("short_ctx prompt_lens:", [x["prompt_len"] for x in short_suite])
    print("long_ctx  prompt_lens:", [x["prompt_len"] for x in long_suite])
    print("eos_token_id:", out["eos_token_id"])


if __name__ == "__main__":
    main()
