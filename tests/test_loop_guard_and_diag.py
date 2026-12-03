"""Deterministic CPU unit tests for causal loop guard, cross_doc swap, val_diag_34, and MLX 0.8.1 guard."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

from eahtr.halo_export import guard_mlx_gemma4_image_processor
from eahtr.loop_guard import (
    CausalSuffixLoopStoppingCriteria,
    build_cross_doc_swap_indices,
    compute_edit_ops_breakdown,
    decode_page_with_loop_guard,
    detect_suffix_token_loop,
    resolve_stop_ids,
)


def test_detect_suffix_token_loop_thresholds_and_clean_ledger() -> None:
    # L=1..6 requires 5 repeats
    assert detect_suffix_token_loop([10, 20, 99, 99, 99, 99]) is None
    assert detect_suffix_token_loop([10, 20, 99, 99, 99, 99, 99]) == (3, 1, 5)
    assert detect_suffix_token_loop([1, 2, 3, 4] * 4 + [1, 2, 3, 4]) == (4, 4, 5)

    # L=7..24 requires 4 repeats
    unit8 = list(range(100, 108))
    assert detect_suffix_token_loop([1, 2] + unit8 * 3) is None
    assert detect_suffix_token_loop([1, 2] + unit8 * 4) == (10, 8, 4)

    # L=25..256 requires 3 repeats
    unit30 = list(range(200, 230))
    assert detect_suffix_token_loop([7] + unit30 * 2) is None
    assert detect_suffix_token_loop([7] + unit30 * 3) == (31, 30, 3)

    # Genuine ledger ditto lines with varying amounts/newlines must not false-trigger
    ditto_tokens = [10, 20, 30, 11, 10, 20, 31, 12, 10, 20, 32, 13, 10, 20, 33, 14]
    assert detect_suffix_token_loop(ditto_tokens) is None


def test_build_cross_doc_swap_indices_and_edit_ops_breakdown() -> None:
    rows = [
        {"record_id": "r1", "document_id": "docA", "text": "a" * 100},
        {"record_id": "r2", "document_id": "docA", "text": "a" * 50},
        {"record_id": "r3", "document_id": "docB", "text": "b" * 102},
        {"record_id": "r4", "document_id": "docC", "text": "c" * 48},
    ]
    mapping = build_cross_doc_swap_indices(rows)
    assert len(mapping) == 4
    for i, j in enumerate(mapping):
        assert rows[j]["document_id"] != rows[i]["document_id"]
    assert build_cross_doc_swap_indices([rows[0]]) == [0]

    ops = compute_edit_ops_breakdown(
        [
            {"prediction": "abXY", "reference": "acX"},  # 1 sub (b->c), 1 ins (Y)
        ]
    )
    assert ops["char_substitutions"] == 1
    assert ops["char_insertions"] == 1
    assert ops["char_deletions"] == 0
    assert ops["insertion_rate_pct"] == 33.33
    assert ops["deletion_rate_pct"] == 0.0


def test_decode_page_with_loop_guard_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: object) -> None:
            return None

    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    fake_torch.bool = "bool"  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, **kw: data  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _Seq(list):
        @property
        def shape(self) -> tuple[int, ...]:
            if self and isinstance(self[0], list):
                return (len(self), len(self[0]))
            return (len(self),)

        def __getitem__(self, item: object) -> object:
            if isinstance(item, tuple):
                r, c = item
                return _Seq(self[r][c])
            return super().__getitem__(item)  # type: ignore[index]

        def tolist(self) -> list:
            return list(self)

    class _Tok:
        eos_token_id = 1
        eot_token_id = 106
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return {"<turn|>": 106, "<eos>": 1, "<end_of_turn>": 106}.get(tok_str, 3)

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            if skip_special_tokens:
                return " ".join(str(x) for x in ids if x not in (1, 106))
            return " ".join(str(x) for x in ids)

    class _Proc:
        tokenizer = _Tok()

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    class _Model:
        generation_config = types.SimpleNamespace(eos_token_id=[1, 106])

        def __init__(self, script: list[tuple[list[int], bool]]) -> None:
            self._script = list(script)
            self.calls: list[float] = []

        def generate(self, **kw: object) -> _Seq:
            self.calls.append(float(kw.get("repetition_penalty", 1.0)))  # type: ignore[arg-type]
            gen_ids, expect_trigger = self._script.pop(0)
            full = [999, 998] + gen_ids
            if kw.get("stopping_criteria"):
                crit = kw["stopping_criteria"][0]  # type: ignore[index]
                assert crit(_Seq([full])) is expect_trigger
            return _Seq([full])

    proc = _Proc()
    stop_ids = resolve_stop_ids(_Model([]), proc)
    assert stop_ids == {1, 106}
    inputs = {"input_ids": _Seq([[999, 998]])}

    # 0. loop_guard=False (off)
    m_off = _Model([([10, 20, 106], False)])
    res_off = decode_page_with_loop_guard(
        m_off, proc, inputs, cap=64, repetition_penalty=1.0, loop_guard=False, retry_penalty=1.08, loop_guard_retry=True, stop_ids=stop_ids
    )
    assert res_off["loop_guard_outcome"] == "off"
    assert res_off["finish_reason"] == "stop"
    assert res_off["terminated_with_eos"] is True

    # 1. Clean primary stop + ditto text zero false trigger
    m_clean = _Model([([10, 20, 30, 10, 20, 31, 106], False)])
    res_clean = decode_page_with_loop_guard(
        m_clean, proc, inputs, cap=64, repetition_penalty=1.0, loop_guard=True, retry_penalty=1.08, loop_guard_retry=True, stop_ids=stop_ids
    )
    assert res_clean["loop_guard_outcome"] == "clean_primary"
    assert res_clean["terminated_with_eos"] is True
    assert res_clean["loop_guard_triggered"] is False
    assert m_clean.calls == [1.0]

    # 2. Trigger + retry clean
    m_retry = _Model([
        ([10, 20] + [7] * 5, True),
        ([10, 20, 30, 106], False),
    ])
    res_retry = decode_page_with_loop_guard(
        m_retry, proc, inputs, cap=64, repetition_penalty=1.0, loop_guard=True, retry_penalty=1.08, loop_guard_retry=True, stop_ids=stop_ids
    )
    assert res_retry["loop_guard_outcome"] == "retried_clean"
    assert res_retry["terminated_with_eos"] is True
    assert res_retry["loop_guard_triggered"] is True
    assert res_retry["text"] == "10 20 30"
    assert m_retry.calls == [1.0, 1.08]

    # 3. Trigger + retry also loops -> trim fallback keeps pre-loop prefix
    m_trim = _Model([
        ([10, 20] + [7] * 5, True),
        ([10] + [8] * 5, True),
    ])
    res_trim = decode_page_with_loop_guard(
        m_trim, proc, inputs, cap=64, repetition_penalty=1.0, loop_guard=True, retry_penalty=1.08, loop_guard_retry=True, stop_ids=stop_ids
    )
    assert res_trim["loop_guard_outcome"] == "prefix_trimmed"
    assert res_trim["finish_reason"] == "loop_guard_trimmed"
    assert res_trim["terminated_with_eos"] is False
    assert res_trim["text"] == "10 20 7"


def test_merge_and_eval_cli_loop_guard_and_cross_doc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("merge_and_eval_halo", repo_root / "scripts" / "merge_and_eval_halo.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeImg:
        def convert(self, mode: str) -> "_FakeImg":
            return self

    fake_pil = types.ModuleType("PIL")
    fake_pil_img = types.ModuleType("PIL.Image")
    fake_pil_img.open = lambda p: _FakeImg()  # type: ignore[attr-defined]
    fake_pil.Image = fake_pil_img  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_img)

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.bool = "bool"  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, **kw: data  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: object) -> None:
            return None

    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _Seq(list):
        @property
        def shape(self) -> tuple[int, ...]:
            return (len(self), len(self[0])) if self and isinstance(self[0], list) else (len(self),)

        def __getitem__(self, item: object) -> object:
            if isinstance(item, tuple):
                return _Seq(self[item[0]][item[1]])
            return super().__getitem__(item)  # type: ignore[index]

        def to(self, dev: object) -> "_Seq":
            return self

        def tolist(self) -> list:
            return list(self)

    class _FakeInputs(dict):
        def to(self, dev: object) -> "_FakeInputs":
            return self

    class _FakeProc:
        tokenizer = types.SimpleNamespace(eos_token_id=1, eot_token_id=106, unk_token_id=3, convert_tokens_to_ids=lambda s: 106 if s == "<turn|>" else 1)

        @classmethod
        def from_pretrained(cls, *a: object) -> "_FakeProc":
            return cls()

        def apply_chat_template(self, msgs: object, **kw: object) -> str:
            assert kw.get("enable_thinking") is False
            return "PROMPT"

        def __call__(self, text: object, images: object, return_tensors: str = "pt") -> _FakeInputs:
            return _FakeInputs({"input_ids": _Seq([[900]])})

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "Dear Sir" if 11 in ids else "Wrong"

    class _FakeModel:
        device = "cpu"
        generation_config = types.SimpleNamespace(eos_token_id=[1, 106])

        @classmethod
        def from_pretrained(cls, *a: object, **kw: object) -> "_FakeModel":
            return cls()

        def eval(self) -> None:
            return None

        def generate(self, **kw: object) -> _Seq:
            rp = float(kw.get("repetition_penalty", 1.0))
            full = [900, 11, 7, 7, 7, 7, 7] if rp == 1.0 else [900, 11, 106]
            if kw.get("stopping_criteria"):
                kw["stopping_criteria"][0](_Seq([full]))  # type: ignore[index]
            return _Seq([full])

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = _FakeProc  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    img_a.write_bytes(b"a")
    img_b.write_bytes(b"b")
    eval_jsonl = tmp_path / "val.jsonl"
    eval_jsonl.write_text(
        "\n".join([
            json.dumps({"record_id": "r1", "document_id": "d1", "split": "val", "image_path": str(img_a), "text": "Dear Sir"}),
            json.dumps({"record_id": "r2", "document_id": "d2", "split": "val", "image_path": str(img_b), "text": "Dear Sir"}),
        ]) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge_and_eval_halo.py",
            "--model-dir",
            "google/gemma-4-12B-it",
            "--allow-raw-base-model",
            "--eval-jsonl",
            str(eval_jsonl),
            "--out-json",
            str(out_json),
            "--loop-guard",
            "--loop-guard-retry",
            "--swap-images",
            "--swap-mode",
            "cross_doc",
        ],
    )
    assert mod.main() == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    scores = payload["scores"]
    assert scores["eos_terminated_pages"] == 2
    assert scores["loop_guard_enabled"] is True
    assert scores["loop_guard_retry"] is True
    assert scores["loop_guard_triggered_pages"] == 2
    assert scores["loop_guard_retried_clean_pages"] == 2
    assert scores["eval_provenance"]["swap_mode"] == "cross_doc"
    assert "insertion_rate_pct" in scores and "deletion_rate_pct" in scores


def test_build_val_diag_34_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_val_diag_34", repo_root / "scripts" / "build_val_diag_34.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    val_path = tmp_path / "val.jsonl"
    rows = [json.dumps({"record_id": rid, "text": "x"}) for rid in mod.CAPPED_17_IDS]
    rows += [json.dumps({"record_id": rid, "text": "y"}) for rid in mod.CLEAN_LEDGER_17_IDS]
    val_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_jsonl = tmp_path / "val_diag_34.jsonl"
    out_meta = tmp_path / "val_diag_34_meta.json"
    monkeypatch.setattr(sys, "argv", ["build_val_diag_34.py", "--val-jsonl", str(val_path), "--out-jsonl", str(out_jsonl), "--out-meta", str(out_meta)])
    assert mod.main() == 0
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 34
    meta = json.loads(out_meta.read_text(encoding="utf-8"))
    assert meta["total_pages"] == 34

    bad_val = tmp_path / "bad_val.jsonl"
    bad_val.write_text(json.dumps({"record_id": "only_one"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build_val_diag_34.py", "--val-jsonl", str(bad_val), "--out-jsonl", str(out_jsonl)])
    assert mod.main() == 2


def test_guard_mlx_gemma4_image_processor_repairs_280_reset(tmp_path: Path) -> None:
    model_dir = tmp_path / "mlx_gemma4"
    model_dir.mkdir()
    (model_dir / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 1120, "image_processor": {"max_soft_tokens": 1120, "patch_size": 16, "pooling_kernel_size": 3, "image_processor_type": "Gemma4UnifiedImageProcessor"}}),
        encoding="utf-8",
    )

    class _FakeUnifiedIP:
        def __init__(self, max_soft_tokens: int = 280, patch_size: int = 16, pooling_kernel_size: int = 3) -> None:
            self.max_soft_tokens = max_soft_tokens
            self.patch_size = patch_size
            self.pooling_kernel_size = pooling_kernel_size

    proc = types.SimpleNamespace(image_processor=_FakeUnifiedIP(max_soft_tokens=280), image_seq_length=280)
    res_reset = guard_mlx_gemma4_image_processor(proc, model_dir)
    assert res_reset == {"was_reset": True, "before_soft_tokens": 280, "after_soft_tokens": 1120, "reloaded": True}
    assert proc.image_processor.max_soft_tokens == 1120
    assert proc.image_seq_length == 1120

    res_clean = guard_mlx_gemma4_image_processor(proc, model_dir)
    assert res_clean == {"was_reset": False, "before_soft_tokens": 1120, "after_soft_tokens": 1120, "reloaded": False}

    with pytest.raises(FileNotFoundError):
        guard_mlx_gemma4_image_processor(proc, tmp_path / "missing_dir")
