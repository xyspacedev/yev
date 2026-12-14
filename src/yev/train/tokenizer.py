"""Load a base model's tokenizer, running the model's own tokenizer code only when its config asks for it.

Qwen4 ships its tokenizer as code (``auto_map`` in tokenizer_config.json, needs tiktoken and xgrammar). Its Jinja
template in ``tokenizer-compat/`` gives the same text but turns a literal ``<think>`` inside a document into a control
token, so yev loads the reference tokenizer. Bases without ``auto_map`` (Qwen3.5, Qwen3.6) load as before.
"""
from __future__ import annotations

import json
from pathlib import Path


def _auto_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer


def needs_remote_code(path: str) -> bool:
    cfg = Path(path) / "tokenizer_config.json"
    return cfg.is_file() and "AutoTokenizer" in json.loads(cfg.read_text()).get("auto_map", {})


def load_tokenizer(path: str):
    kw = {"trust_remote_code": True} if needs_remote_code(path) else {}
    return _auto_tokenizer().from_pretrained(path, **kw)
