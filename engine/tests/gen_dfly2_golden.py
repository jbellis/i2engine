#!/usr/bin/env python3
"""Generate a deterministic CPU golden fixture for Inkling-2-Mini DFly2."""

import json
import os
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open


SNAPSHOT = Path(
    "/home/jonathan/.cache/huggingface/hub/models--shisuiki--Inkling-2-Mini-DFly2"
    "/snapshots/234bad5b12c39da6ebb77dae31395998c2cc978a"
)
TARGET_WEIGHTS = Path(
    "/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini/model-00001-of-00001.safetensors"
)
OUTPUT = Path(__file__).resolve().parents[2] / ".auto/tmp/dfly2_golden.bin"

HIDDEN = 2304
KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 8
VOCAB_SIZE = 200058
CLIP = 22.627416997969522
EPS = 1e-6


def write_u32(f, value):
    f.write(struct.pack("<I", int(value)))


def write_i32_tensor(f, tensor):
    f.write(tensor.to(torch.int32).contiguous().numpy().astype("<i4", copy=False).tobytes())


def write_float_tensor(f, tensor):
    values = tensor.detach().to(torch.float32).contiguous().numpy()
    if not torch.isfinite(tensor).all():
        raise ValueError("non-finite tensor in generated fixture")
    f.write(values.astype("<f4", copy=False).tobytes())


def write_bf16_bits(f, tensor):
    if tensor.dtype != torch.bfloat16:
        tensor = tensor.to(torch.bfloat16)
    f.write(tensor.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes())


def load_target_weights():
    with safe_open(TARGET_WEIGHTS, framework="pt", device="cpu") as f:
        embed = f.get_tensor("model.llm.embed.weight")
        embed_norm = f.get_tensor("model.llm.embed_norm.weight")
        unembed = f.get_tensor("model.llm.unembed.weight")[:VOCAB_SIZE]
    assert tuple(embed.shape) == (201024, HIDDEN) and embed.dtype == torch.bfloat16
    assert tuple(embed_norm.shape) == (HIDDEN,) and embed_norm.dtype == torch.bfloat16
    assert tuple(unembed.shape) == (VOCAB_SIZE, HIDDEN) and unembed.dtype == torch.bfloat16
    return embed, embed_norm, unembed


def make_context_kv(ctx_len, batch, generator, kernels):
    # A normal vector with sigma=2 has typical norm above the clip threshold,
    # producing realistic post-clip keys. Values are independently unit RMS.
    k = torch.randn((batch, KV_HEADS, ctx_len, HEAD_DIM), generator=generator, dtype=torch.float32) * 2.0
    k = kernels.i2m_l2_clip(k, None, CLIP, EPS).to(torch.bfloat16)
    v = torch.randn((batch, KV_HEADS, ctx_len, HEAD_DIM), generator=generator, dtype=torch.float32)
    v = kernels.i2m_rms_norm(v, None, EPS)
    return k, v.to(torch.bfloat16)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES=""; this generator is CPU-only.')
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(1234)

    # reference_model imports `kernels`; map that name to the snapshot's module.
    sys.path.insert(0, str(SNAPSHOT))
    import reference_kernels

    sys.modules["kernels"] = reference_kernels
    import reference_model

    cfg = reference_model.I2MDFly2Config.from_dict(json.loads((SNAPSHOT / "config.json").read_text()))
    model = reference_model.I2MDFly2DraftModel(cfg).to(device="cpu", dtype=torch.bfloat16).eval()
    with safe_open(SNAPSHOT / "model.safetensors", framework="pt", device="cpu") as f:
        state = {key: f.get_tensor(key) for key in f.keys()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.requires_grad_(False)
    embed, embed_norm, lm_head = load_target_weights()

    def embed_norm_fn(ids):
        return reference_kernels.i2m_rms_norm(embed[ids], embed_norm, eps=EPS)

    cases = [(2, 64), (1, 8500)]
    summaries = []
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("wb") as out, torch.inference_mode():
        write_u32(out, 0x44464C32)
        write_u32(out, 1)
        write_u32(out, len(cases))

        for case_idx, (batch, ctx_len) in enumerate(cases):
            gen = torch.Generator(device="cpu").manual_seed(1234 + case_idx)
            anchor_tok = torch.randint(VOCAB_SIZE, (batch,), generator=gen, dtype=torch.int64)
            prev = torch.randn((batch, HIDDEN), generator=gen, dtype=torch.float32)
            prev = prev * torch.rsqrt(prev.square().mean(dim=-1, keepdim=True) + EPS)
            prev *= torch.empty((batch, 1), dtype=torch.float32).uniform_(0.8, 1.2, generator=gen)
            prev = prev.to(torch.bfloat16)
            target_kvs = [make_context_kv(ctx_len, batch, gen, reference_kernels) for _ in range(3)]

            taps = {}

            def capture_stage_a(_module, args):
                taps["stage_a"] = args[0].detach().float().clone()

            def capture_stage_b(_module, _args, result):
                taps["stage_b"] = result.detach().float().clone()

            hooks = [
                model.layers[0].register_forward_pre_hook(capture_stage_a),
                model.norm.register_forward_hook(capture_stage_b),
            ]
            correction_impl = model.hidden_correction.forward_single_slot

            def capture_corrected(*args, **kwargs):
                result = correction_impl(*args, **kwargs)
                taps.setdefault("stage_c", []).append(result[0].detach().float().clone())
                return result

            model.hidden_correction.forward_single_slot = capture_corrected
            draft_ids, draft_logits = model.draft_one_block(
                anchor_tok, prev, target_kvs, anchor_pos=ctx_len, embed_norm_fn=embed_norm_fn,
                lm_head_weight=lm_head, temperature=0.0,
            )
            for hook in hooks:
                hook.remove()
            model.hidden_correction.forward_single_slot = correction_impl

            # First correction call is slot 0, then calls for slots 1..7.
            stage_c = torch.cat(taps["stage_c"][1:], dim=1)
            top1 = draft_logits.max(dim=-1).values
            expected = {
                "stage_a": (batch, BLOCK_SIZE, HIDDEN),
                "stage_b": (batch, BLOCK_SIZE, HIDDEN),
                "stage_c": (batch, BLOCK_SIZE - 1, HIDDEN),
            }
            for key, shape in expected.items():
                if tuple((stage_c if key == "stage_c" else taps[key]).shape) != shape:
                    raise RuntimeError(f"{key} shape mismatch")
            if not all(torch.isfinite(x).all() for x in (taps["stage_a"], taps["stage_b"], stage_c, top1)):
                raise ValueError(f"case {case_idx}: NaN/Inf detected")

            write_u32(out, batch)
            write_u32(out, ctx_len)
            write_u32(out, HIDDEN)
            write_u32(out, KV_HEADS)
            write_u32(out, HEAD_DIM)
            write_u32(out, BLOCK_SIZE)
            write_i32_tensor(out, anchor_tok)
            write_bf16_bits(out, prev)
            for k, v in target_kvs:
                # On disk K and V each use token-major [B, ctx, kv_head, dim].
                write_bf16_bits(out, k.permute(0, 2, 1, 3))
                write_bf16_bits(out, v.permute(0, 2, 1, 3))
            write_float_tensor(out, taps["stage_a"])
            write_float_tensor(out, taps["stage_b"])
            write_float_tensor(out, stage_c)
            write_i32_tensor(out, draft_ids)
            write_float_tensor(out, top1)

            summaries.append(
                f"case {case_idx}: B={batch} ctx_len={ctx_len}\n"
                f"  anchor_tok={anchor_tok.tolist()}\n"
                f"  draft_ids={draft_ids.tolist()}\n"
                f"  top1_logits={top1.tolist()}\n"
                f"  stage_a_norms={torch.linalg.vector_norm(taps['stage_a'].flatten(1), dim=1).tolist()}\n"
                f"  stage_b_norms={torch.linalg.vector_norm(taps['stage_b'].flatten(1), dim=1).tolist()}\n"
                f"  stage_c_norms={torch.linalg.vector_norm(stage_c.flatten(1), dim=1).tolist()}\n"
                f"  bytes_written={out.tell()}\n"
            )

    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print("".join(summaries), end="")


if __name__ == "__main__":
    main()
