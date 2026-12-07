"""Tests for the one-shot best-base arm: exemplar selection guards, message layout, and the eval CLI."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from eahtr.oneshot import build_transcription_messages, exemplar_provenance, select_oneshot_exemplar


def _words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def _train(rid: str, n_words: int, **extra: Any) -> dict[str, Any]:
    row = {
        "record_id": rid,
        "document_id": f"doc_{rid}",
        "writer_key": f"hand_{rid}",
        "split": "train",
        "image_path": f"/imgs/{rid}.jpg",
        "text": _words(n_words),
    }
    row.update(extra)
    return row


EVAL = [
    {"record_id": "v1", "document_id": "doc_eval", "writer_key": "hand_eval", "split": "val", "image_path": "/imgs/v1.jpg", "text": "x"},
]


def test_default_choice_is_median_length_and_deterministic() -> None:
    train = [_train("t3", 60), _train("t1", 100), _train("t2", 140), _train("t4", 100), _train("t5", 30)]
    first = select_oneshot_exemplar(train, EVAL)
    again = select_oneshot_exemplar(list(reversed(train)), EVAL)
    # t5 is below the 40-word floor; median of 60/100/100/140 is 100; tie broken by record_id.
    assert first["record_id"] == "t1"
    assert again["record_id"] == "t1"


@pytest.mark.parametrize(
    "leak",
    [
        {"record_id": "v1"},
        {"document_id": "doc_eval"},
        {"writer_key": "hand_eval"},
        {"image_path": "/imgs/v1.jpg"},
    ],
)
def test_exemplar_sharing_anything_with_eval_panel_is_never_chosen(leak: dict[str, str]) -> None:
    leaky = _train("leaky", 100, **leak)
    safe = _train("safe", 200)
    assert select_oneshot_exemplar([leaky, safe], EVAL)["record_id"] == "safe"
    with pytest.raises(ValueError, match="shares"):
        select_oneshot_exemplar([leaky, safe], EVAL, record_id=leaky["record_id"])
    with pytest.raises(ValueError, match="No eligible"):
        select_oneshot_exemplar([leaky], EVAL)


def test_blank_writer_key_is_not_treated_as_a_match() -> None:
    eval_blank = [dict(EVAL[0], writer_key="")]
    row = _train("t1", 100, writer_key="")
    assert select_oneshot_exemplar([row], eval_blank)["record_id"] == "t1"


def test_non_train_split_and_missing_fields_are_refused() -> None:
    val_row = _train("vx", 100, split="val")
    with pytest.raises(ValueError, match="not 'train'"):
        select_oneshot_exemplar([val_row], EVAL, record_id="vx")
    with pytest.raises(ValueError, match="No eligible"):
        select_oneshot_exemplar([val_row, _train("empty", 0, text="")], EVAL)
    with pytest.raises(ValueError, match="not found"):
        select_oneshot_exemplar([_train("t1", 100)], EVAL, record_id="nope")
    with pytest.raises(ValueError, match="empty"):
        select_oneshot_exemplar([], EVAL)
    # A row with no split has not been through the train/eval split audit.
    unsplit = _train("unsplit", 100)
    del unsplit["split"]
    with pytest.raises(ValueError, match="not 'train'"):
        select_oneshot_exemplar([unsplit], EVAL, record_id="unsplit")
    with pytest.raises(ValueError, match="No eligible"):
        select_oneshot_exemplar([unsplit], EVAL)


def test_explicit_record_id_skips_length_window() -> None:
    short = _train("short", 10)
    assert select_oneshot_exemplar([short], EVAL, record_id="short")["record_id"] == "short"


def test_messages_zero_shot_unchanged_and_one_shot_layout() -> None:
    assert build_transcription_messages("P") == [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "P"}]}
    ]
    msgs = build_transcription_messages("P", "Dear Sir")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == [{"type": "text", "text": "Dear Sir"}]
    assert sum(1 for m in msgs for c in m["content"] if c["type"] == "image") == 2


def test_provenance_hashes_text_and_image(tmp_path: Path) -> None:
    img = tmp_path / "ex.jpg"
    img.write_bytes(b"pixels")
    prov = exemplar_provenance(_train("t1", 3, image_path=str(img)))
    assert prov["record_id"] == "t1"
    assert prov["word_count"] == 3
    assert prov["image_sha256"] == hashlib.sha256(b"pixels").hexdigest()
    assert prov["text_sha256"] == hashlib.sha256(_words(3).encode("utf-8")).hexdigest()
    with pytest.raises(FileNotFoundError, match="t2"):
        exemplar_provenance(_train("t2", 3, image_path=str(tmp_path / "t2.jpg")))


def _load_cli(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("merge_and_eval_halo", repo_root / "scripts" / "merge_and_eval_halo.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeImg:
        def __init__(self, path: object) -> None:
            self.path = str(path)

        def convert(self, mode: str) -> "_FakeImg":
            return _FakeImg(self.path)

        def close(self) -> None:
            return None

        def __enter__(self) -> "_FakeImg":
            return self

        def __exit__(self, *a: object) -> None:
            return None

    fake_pil = types.ModuleType("PIL")
    fake_pil_img = types.ModuleType("PIL.Image")
    fake_pil_img.open = lambda p: _FakeImg(p)  # type: ignore[attr-defined]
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

        def apply_chat_template(self, msgs: Any, **kw: object) -> str:
            assert kw.get("enable_thinking") is False
            seen.setdefault("msgs", []).append(msgs)
            return "PROMPT"

        def __call__(self, text: object, images: Any, return_tensors: str = "pt") -> _FakeInputs:
            seen.setdefault("images", []).append(images)
            return _FakeInputs({"input_ids": _Seq([[900]])})

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "Dear Sir"

    class _FakeModel:
        device = "cpu"
        generation_config = types.SimpleNamespace(eos_token_id=[1, 106])

        @classmethod
        def from_pretrained(cls, *a: object, **kw: object) -> "_FakeModel":
            return cls()

        def eval(self) -> None:
            return None

        def generate(self, **kw: object) -> _Seq:
            return _Seq([[900, 11, 106]])

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = _FakeProc  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    return mod


def _write_manifests(tmp_path: Path, *, train_doc: str = "doc_train") -> tuple[Path, Path]:
    for name in ("v1", "v2", "t1"):
        (tmp_path / f"{name}.png").write_bytes(name.encode())
    eval_jsonl = tmp_path / "val.jsonl"
    eval_jsonl.write_text(
        "\n".join(
            json.dumps({"record_id": r, "document_id": f"doc_{r}", "split": "val", "image_path": str(tmp_path / f"{r}.png"), "text": "Dear Sir"})
            for r in ("v1", "v2")
        )
        + "\n",
        encoding="utf-8",
    )
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({"record_id": "t1", "document_id": train_doc, "split": "train", "image_path": str(tmp_path / "t1.png"), "text": _words(80)}) + "\n",
        encoding="utf-8",
    )
    return eval_jsonl, train_jsonl


def _argv(eval_jsonl: Path, out_json: Path, *extra: str) -> list[str]:
    return [
        "merge_and_eval_halo.py",
        "--model-dir",
        "google/gemma-4-12B-it",
        "--allow-raw-base-model",
        "--eval-jsonl",
        str(eval_jsonl),
        "--out-json",
        str(out_json),
        *extra,
    ]


def test_cli_one_shot_puts_exemplar_image_first_and_records_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    mod = _load_cli(monkeypatch, seen)
    eval_jsonl, train_jsonl = _write_manifests(tmp_path)
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json, "--loop-guard", "--loop-guard-retry", "--oneshot-exemplar-jsonl", str(train_jsonl)))
    assert mod.main() == 0

    assert len(seen["images"]) == 2
    for call, page in zip(seen["images"], ("v1", "v2")):
        assert len(call) == 1 and len(call[0]) == 2
        assert call[0][0].path.endswith("t1.png")
        assert call[0][1].path.endswith(f"{page}.png")
    for msgs in seen["msgs"]:
        assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
        assert msgs[1]["content"][0]["text"] == _words(80)

    scores = json.loads(out_json.read_text(encoding="utf-8"))["scores"]
    assert scores["prompt_mode"] == "one_shot"
    assert scores["oneshot_exemplar"]["record_id"] == "t1"
    assert scores["oneshot_exemplar"]["image_sha256"] == hashlib.sha256(b"t1").hexdigest()
    assert scores["eval_provenance"]["oneshot_exemplar_jsonl"] == str(train_jsonl)
    assert scores["loop_guard_enabled"] is True


def test_cli_zero_shot_default_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    mod = _load_cli(monkeypatch, seen)
    eval_jsonl, _ = _write_manifests(tmp_path)
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json))
    assert mod.main() == 0
    assert all(len(call) == 1 and not isinstance(call[0], list) for call in seen["images"])
    assert all(len(msgs) == 1 for msgs in seen["msgs"])
    scores = json.loads(out_json.read_text(encoding="utf-8"))["scores"]
    assert scores["prompt_mode"] == "zero_shot"
    assert scores["oneshot_exemplar"] is None


def test_cli_refuses_leaky_exemplar_and_orphan_record_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_cli(monkeypatch, {})
    eval_jsonl, train_jsonl = _write_manifests(tmp_path, train_doc="doc_v1")
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json, "--oneshot-exemplar-jsonl", str(train_jsonl)))
    assert mod.main() == 2
    assert "No eligible one-shot exemplar" in capsys.readouterr().err
    assert not out_json.exists()

    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json, "--oneshot-record-id", "t1"))
    assert mod.main() == 2
    assert "requires --oneshot-exemplar-jsonl" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json, "--model-family", "inkling2", "--oneshot-exemplar-jsonl", str(train_jsonl)))
    assert mod.main() == 2
    assert "only with --model-family gemma4" in capsys.readouterr().err


def test_cli_missing_exemplar_image_fails_before_model_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_cli(monkeypatch, {})
    loaded: list[str] = []
    monkeypatch.setattr(
        sys.modules["transformers"].AutoModelForImageTextToText,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: loaded.append("model") or cls()),
    )
    eval_jsonl, train_jsonl = _write_manifests(tmp_path)
    (tmp_path / "t1.png").unlink()
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", _argv(eval_jsonl, out_json, "--oneshot-exemplar-jsonl", str(train_jsonl)))
    assert mod.main() == 2
    assert "t1.png" in capsys.readouterr().err
    assert loaded == []
    assert not out_json.exists()
