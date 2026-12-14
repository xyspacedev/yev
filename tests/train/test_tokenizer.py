import json

import pytest

from yev.train import tokenizer as T


@pytest.fixture
def calls(monkeypatch):
    seen = []

    class FakeAuto:
        @staticmethod
        def from_pretrained(path, **kw):
            seen.append((path, kw))
            return "tok"

    monkeypatch.setattr(T, "_auto_tokenizer", lambda: FakeAuto)
    return seen


def _model_dir(tmp_path, cfg):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def test_plain_tokenizer_has_no_remote_code(tmp_path, calls):
    d = _model_dir(tmp_path, {"tokenizer_class": "Qwen2Tokenizer"})
    assert T.load_tokenizer(d) == "tok"
    assert calls == [(d, {})]


def test_auto_map_tokenizer_loads_remote_code(tmp_path, calls):
    d = _model_dir(tmp_path, {"tokenizer_class": "Qwen4Tokenizer",
                              "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}})
    T.load_tokenizer(d)
    assert calls == [(d, {"trust_remote_code": True})]


def test_hub_id_without_local_dir_has_no_remote_code(calls):
    T.load_tokenizer("Qwen/Qwen3.5-4B-Base")
    assert calls == [("Qwen/Qwen3.5-4B-Base", {})]
