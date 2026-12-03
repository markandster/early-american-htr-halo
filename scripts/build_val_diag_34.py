#!/usr/bin/env python3
"""Build stratified val_diag_34.jsonl (17 union capped/loop pages + 17 clean/ledger ditto pages)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Exact 17 union length-capped pages across Stage 1 (12) and Stage 2 SMPO (13) on val.jsonl.
CAPPED_17_IDS: tuple[str, ...] = (
    "revcity-apsrevcity_12470",
    "revcity-apsrevcity_12473",
    "revcity-apsrevcity_12490",
    "revcity-apsrevcity_12493",
    "revcity-apsrevcity_27112",
    "revcity-apsrevcity_7881",
    "revcity-apsrevcity_7892",
    "revcity-apsrevcity_7898",
    "revcity-apsrevcity_7900",
    "revcity-apsrevcity_7911",
    "revcity-apsrevcity_7913",
    "revcity-apsrevcity_7931",
    "revcity-apsrevcity_7935",
    "revcity-hsprevcity_9910",
    "revcity-hsprevcity_9913",
    "revcity-hsprevcity_9915",
    "revcity-hsprevcity_9918",
)

# 17 stratified clean/ledger pages (including known ditto/do ledger controls apsrevcity_7921 & 7933)
# that never capped in Stage 1 or Stage 2, used to assert 0 false triggers & <=+0.10 pp clean CER drift.
CLEAN_LEDGER_17_IDS: tuple[str, ...] = (
    "revcity-apsrevcity_7921",
    "revcity-apsrevcity_7933",
    "revcity-apsrevcity_10874",
    "revcity-apsrevcity_11398",
    "revcity-apsrevcity_12475",
    "revcity-apsrevcity_12488",
    "revcity-apsrevcity_132",
    "revcity-apsrevcity_25023",
    "revcity-apsrevcity_26682",
    "revcity-apsrevcity_26806",
    "revcity-apsrevcity_577",
    "revcity-apsrevcity_7893",
    "revcity-apsrevcity_7926",
    "revcity-apsrevcity_7930",
    "revcity-hsprevcity_7093",
    "revcity-hsprevcity_7096",
    "revcity-hsprevcity_9912",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create val_diag_34.jsonl (17 capped + 17 clean/ledger pages).")
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--out-meta", type=Path, default=None)
    args = parser.parse_args()

    by_id: dict[str, str] = {}
    ordered_ids: list[str] = []
    for raw in args.val_jsonl.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        rid = str(row["record_id"]).strip()
        by_id[rid] = line
        ordered_ids.append(rid)

    capped_set = set(CAPPED_17_IDS)
    selected_clean = [rid for rid in CLEAN_LEDGER_17_IDS if rid in by_id and rid not in capped_set]
    if len(selected_clean) < 17:
        for rid in ordered_ids:
            if rid not in capped_set and rid not in selected_clean:
                selected_clean.append(rid)
                if len(selected_clean) == 17:
                    break

    missing_capped = [rid for rid in CAPPED_17_IDS if rid not in by_id]
    if missing_capped:
        print(f"Missing expected capped IDs in {args.val_jsonl}: {missing_capped}", file=sys.stderr)
        return 2

    selected_ids = list(CAPPED_17_IDS) + selected_clean[:17]
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text("\n".join(by_id[rid] for rid in selected_ids) + "\n", encoding="utf-8")

    meta = {
        "total_pages": len(selected_ids),
        "capped_17_ids": list(CAPPED_17_IDS),
        "clean_17_ids": selected_clean[:17],
    }
    if args.out_meta is not None:
        args.out_meta.parent.mkdir(parents=True, exist_ok=True)
        args.out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(selected_ids)} records to {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
