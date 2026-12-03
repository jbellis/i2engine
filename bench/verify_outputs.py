#!/usr/bin/env python3
"""Correctness verification script comparing custom C++/CUDA engine outputs
against vLLM's ground-truth reference outputs (`bench/vllm_reference.json`).

Checks:
1. Greedy token prefix agreement on all 8 `short_ctx` prompts (and `long_ctx` prompt 0 if present).
2. At any early divergence (< 16), reports vLLM's top-3 logprobs & margin for diagnostics.
3. Exact output length and valid token IDs (0 <= id < 200058).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Path to bench/vllm_reference.json")
    ap.add_argument("--cand", required=True, help="Path to candidate engine output JSON")
    ap.add_argument("--min-prefix-match", type=int, default=4,
                    help="Minimum exact greedy prefix match required per short_ctx stream")
    ap.add_argument("--min-mean-prefix", type=float, default=12.0,
                    help="Minimum mean exact greedy prefix match across all 8 streams")
    ap.add_argument("--min-step0-match", type=int, default=8,
                    help="Minimum streams matching step-0 greedy argmax token (out of 8)")
    ap.add_argument("--max-vocab-id", type=int, default=200058)
    args = ap.parse_args()

    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))

    ref_short = ref.get("short_ctx_no_spec") or ref.get("short_ctx") or ref.get("outputs")
    if ref_short is None:
        print(f"ERROR: Could not locate short_ctx reference outputs in {args.ref}")
        return 1

    cand_short = cand.get("short_ctx", [])
    if len(cand_short) != len(ref_short):
        print(f"ERROR: Expected {len(ref_short)} short_ctx candidate outputs, got {len(cand_short)}")
        return 1

    prefixes = []
    step0_matches = 0
    errors = []

    for i, (r_item, c_item) in enumerate(zip(ref_short, cand_short)):
        r_toks = r_item["output_token_ids"] if isinstance(r_item, dict) else r_item
        c_toks = c_item["output_token_ids"] if isinstance(c_item, dict) else c_item

        if len(c_toks) < 16:
            errors.append(f"stream {i}: too short ({len(c_toks)} tokens)")
            continue
        for t in c_toks:
            if not isinstance(t, int) or t < 0 or t >= args.max_vocab_id:
                errors.append(f"stream {i}: invalid token id {t}")
                break

        if c_toks[0] == r_toks[0]:
            step0_matches += 1
        match_len = 0
        for a, b in zip(c_toks, r_toks):
            if a == b:
                match_len += 1
            else:
                break
        prefixes.append(match_len)
        diag = ""
        if match_len < 16 and isinstance(r_item, dict) and "first_16_top10_logprobs" in r_item:
            lps = r_item["first_16_top10_logprobs"]
            if match_len < len(lps):
                top = lps[match_len]
                if isinstance(top, dict):
                    top3 = sorted(
                        ((int(k), round(v["logprob"], 4)) for k, v in top.items()),
                        key=lambda kv: -kv[1],
                    )[:3]
                else:
                    top3 = top[:3]
                diag = f" | div@{match_len}: cand={c_toks[match_len]} ref={r_toks[match_len]} top3={top3}"
        print(f"stream {i}: exact_prefix={match_len}/{min(len(c_toks), len(r_toks))}{diag}")

    mean_prefix = sum(prefixes) / max(len(prefixes), 1)
    min_prefix = min(prefixes) if prefixes else 0
    print(f"SUMMARY: step0_matches={step0_matches}/{len(ref_short)} min_prefix={min_prefix} mean_prefix={mean_prefix:.1f}")

    if "long_ctx_prompt0" in ref and "long_ctx" in cand and cand["long_ctx"]:
        r0 = ref["long_ctx_prompt0"]
        r_toks = r0["output_token_ids"] if isinstance(r0, dict) else r0
        c0 = cand["long_ctx"][0]
        c_toks = c0["output_token_ids"] if isinstance(c0, dict) else c0
        lm = 0
        for a, b in zip(c_toks, r_toks):
            if a == b:
                lm += 1
            else:
                break
        print(f"long_ctx[0]: exact_prefix={lm}/{min(len(c_toks), len(r_toks))} "
              f"(cand[:5]={c_toks[:5]} vs ref[:5]={r_toks[:5]})")
        if lm < 1:
            errors.append(f"long_ctx[0] failed step-0 match ({c_toks[:5]} vs {r_toks[:5]})")

    if step0_matches < args.min_step0_match:
        errors.append(f"step0_matches {step0_matches} < {args.min_step0_match}")
    if min_prefix < args.min_prefix_match:
        errors.append(f"min_prefix {min_prefix} < {args.min_prefix_match}")
    if mean_prefix < args.min_mean_prefix:
        errors.append(f"mean_prefix {mean_prefix:.1f} < {args.min_mean_prefix}")

    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
