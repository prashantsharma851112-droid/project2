"""Run Phase 2 provenance, schema, and duplicate audit for MeDAL (bounded sample) and MTSamples."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import requests

from clinicalscribe.config import get_project_root
from clinicalscribe.data.audit import (
    audit_medal_sample_rows,
    audit_mtsamples_csv,
    write_phase2_audit_reports,
)


ZENODO_MEDAL_RECORD_API = "https://zenodo.org/api/records/4482922"
MTSAMPLES_CSV_URL = "https://huggingface.co/datasets/harishnair04/mtsamples/resolve/main/mtsamples.csv"


def stream_medal_sample(sample_size: int = 1000) -> list[list[str]]:
    """Stream only the first `sample_size` rows of MeDAL valid.csv without downloading the full dataset."""
    meta = requests.get(ZENODO_MEDAL_RECORD_API, timeout=20)
    meta.raise_for_status()
    valid_url = next(
        f["links"]["self"] for f in meta.json()["files"] if f["key"] == "valid.csv"
    )
    lines: list[str] = []
    with requests.get(valid_url, stream=True, timeout=30) as resp:
        resp.raise_for_status()
        for idx, line in enumerate(resp.iter_lines(decode_unicode=True)):
            if line is not None:
                lines.append(line)
            if idx >= sample_size:
                break
    reader = csv.reader(lines)
    next(reader, None)  # skip CSV header
    return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 MeDAL & MTSamples audit.")
    parser.add_argument("--medal-sample-size", type=int, default=1000)
    args = parser.parse_args()

    root = get_project_root()
    mt_path = root / "data" / "raw" / "mtsamples.csv"
    if not mt_path.exists():
        mt_path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(MTSAMPLES_CSV_URL, timeout=60)
        resp.raise_for_status()
        mt_path.write_bytes(resp.content)

    mt_result = audit_mtsamples_csv(mt_path)
    medal_rows = stream_medal_sample(sample_size=args.medal_sample_size)
    medal_result = audit_medal_sample_rows(medal_rows, sampled_split="valid.csv")

    outputs = write_phase2_audit_reports(
        root / "reports" / "audits",
        mtsamples_result=mt_result,
        medal_result=medal_result,
    )
    print(f"Wrote Phase 2 audit JSON: {outputs['json']}")
    print(f"Wrote Phase 2 audit Markdown: {outputs['markdown']}")


if __name__ == "__main__":
    main()
