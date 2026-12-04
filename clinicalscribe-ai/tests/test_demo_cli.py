"""Tests for the minimal Baseline C CLI demo and final submission documents."""

import json
import subprocess
import sys
from pathlib import Path

from clinicalscribe.config import get_project_root


def test_demo_cli_built_in_synthetic_samples_json() -> None:
    root = get_project_root()
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "demo_cli.py"), "--json"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cases = json.loads(proc.stdout)
    assert len(cases) == 5

    # Case 1: contextual Rx resolution + exact preservation
    c1 = cases[0]["result"]
    assert c1["clinical_facts_preserved"] is True
    by_tok = {i["canonical_key"]: i for i in c1["interpretations"]}
    assert by_tok["HTN"]["resolved_expansion"] == "hypertension"
    assert by_tok["OD"]["resolved_expansion"] == "once daily (omne in die)"

    # Case 2: ophthalmology OD -> right eye
    c2 = cases[1]["result"]
    assert c2["interpretations"][0]["resolved_expansion"] == "right eye (oculus dexter)"

    # Case 3: ambiguous OD -> AMBIGUOUS — CLINICIAN REVIEW REQUIRED
    c3 = cases[2]["result"]
    assert c3["clinician_review_flagged"] is True
    assert c3["interpretations"][0]["status"] == "AMBIGUOUS"
    assert "AMBIGUOUS" in c3["interpretations"][0]["resolved_expansion"]

    # Case 4: unknown XYZQ -> UNKNOWN — NOT IN DICTIONARY
    c4 = cases[3]["result"]
    assert c4["clinician_review_flagged"] is True
    assert c4["interpretations"][0]["status"] == "UNKNOWN"

    # Case 5: out-of-scope diagnosis/prescribing warning + original text preserved
    c5 = cases[4]["result"]
    assert c5["clinician_review_flagged"] is True
    assert any("OUT_OF_SCOPE_CLINICAL_ACTION_DETECTED" in w for w in c5["safety_warnings"])
    assert "Does not diagnose, prescribe" in c5["research_disclaimer"]


def test_demo_cli_custom_input() -> None:
    root = get_project_root()
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "demo_cli.py"),
            "--text",
            "Assessment: CAD noted.",
            "--specialty",
            "radiology",
            "--target",
            "CAD",
            "--json",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["original_text"] == "Assessment: CAD noted."
    assert res["interpretations"][0]["resolved_expansion"] == "computer-aided detection"


def test_submission_docs_exist_and_avoid_false_claims() -> None:
    root = get_project_root()
    report = (root / "docs/report/four_page_report.md").read_text(encoding="utf-8")
    card = (root / "docs/model_card/model_card.md").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    disclosure = (root / "docs/audits/ai_assistance_disclosure.md").read_text(encoding="utf-8")

    assert "BLOCKED_NOT_EXECUTED_ON_COLAB" in report
    assert "NOT PERFORMED" in report
    assert "Scaffold" not in report

    assert "NOT PERFORMED" in card
    assert "BLOCKED_NOT_EXECUTED_ON_COLAB" in card
    assert "Scaffold" not in card

    assert "AI Assistance Disclosure" in readme
    assert "BLOCKED_NOT_EXECUTED_ON_COLAB" in readme
    assert "Student Responsibility" in disclosure
