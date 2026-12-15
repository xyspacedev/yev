"""Merge a LoRA adapter into a checkpoint's shards in place of `yev export-merged`, without loading the model.

For a quantized base (Qwen4-35B-A3B-FP8): every LoRA target must be an unquantized bf16 weight, so the quantized
experts and their scales are copied byte for byte. Untouched shards are hard links to the base; touched shards are
rewritten with W + (alpha / r) * B @ A, computed in fp32. The base's config, tokenizer and remote code come along.

    python scripts/merge_lora_safetensors.py ADAPTER_DIR BASE_DIR OUT_DIR [--calibration calibration.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil


def target_name(adapter_key: str) -> str:
    """`base_model.model.model.layers.0.x.lora_A.weight` → `model.language_model.layers.0.x.weight`."""
    m = adapter_key[len("base_model.model."):].replace(".lora_A.weight", "")
    return "model.language_model." + m[len("model."):] + ".weight"


def main() -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter"); ap.add_argument("base"); ap.add_argument("out")
    ap.add_argument("--calibration")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    assert not cfg.get("use_dora") and not cfg.get("use_rslora") and not cfg.get("fan_in_fan_out"), cfg
    scale = cfg["lora_alpha"] / cfg["r"]
    shutil.copytree(a.base, a.out, copy_function=os.link, ignore=shutil.ignore_patterns(".cache"))
    if a.calibration:
        shutil.copy(a.calibration, a.out)
    idx = json.load(open(os.path.join(a.out, "model.safetensors.index.json")))["weight_map"]
    ad = load_file(os.path.join(a.adapter, "adapter_model.safetensors"))
    by_shard = collections.defaultdict(list)
    for k in ad:
        if ".lora_A." in k:
            t = target_name(k)
            assert t.replace(".weight", ".weight_scale_inv") not in idx, f"{t} is quantized"
            by_shard[idx[t]].append((t, ad[k], ad[k.replace("lora_A", "lora_B")]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = 0
    for shard, items in by_shard.items():
        path = os.path.join(a.out, shard)
        sd = load_file(path)
        with safe_open(os.path.join(a.base, shard), "pt") as f:
            meta = f.metadata() or {"format": "pt"}
        os.unlink(path)  # break the hard link before writing
        for t, A, B in items:
            w = sd[t]
            assert w.dtype == torch.bfloat16, (t, w.dtype)
            sd[t] = (w.to(dev, torch.float32) + scale * (B.to(dev, torch.float32) @ A.to(dev, torch.float32))).to(torch.bfloat16).cpu()
            n += 1
        save_file(sd, path, metadata=meta)
    print(f"merged {n} tensors in {len(by_shard)} shards (scale {scale})")


if __name__ == "__main__":
    main()
