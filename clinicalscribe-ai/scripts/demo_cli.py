"""Minimal offline CLI demo for ClinicalScribe AI using Phase 4 Baseline C (Non-LLM)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow running directly via `python scripts/demo_cli.py` without setting PYTHONPATH manually
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clinicalscribe.baselines import NonLLMAbbreviationBaseline  # noqa: E402


SYNTHETIC_DEMO_CASES: List[Dict[str, Optional[str]]] = [
    {
        "label": "1. Contextual Resolution (Oral Rx & Conditions)",
        "text": "Pt has HTN and T2DM. Rx: Tab Metformin 500 mg PO BD (1-0-1) x 30 days; Tab Telmisartan 40 mg PO OD.",
        "specialty": "Endocrinology",
        "target": None,
    },
    {
        "label": "2. Context-Dependent Multi-Sense ('OD' in Ophthalmology)",
        "text": "Instill 2 ophthalmic drops in OD eye for vision check.",
        "specialty": "Ophthalmology",
        "target": "OD",
    },
    {
        "label": "3. Ambiguous Abbreviation & Clinician-Review Flag",
        "text": "Take 1 OD.",
        "specialty": None,
        "target": "OD",
    },
    {
        "label": "4. Unknown Abbreviation (No Fabrication)",
        "text": "Evaluate patient for XYZQ prior to discharge.",
        "specialty": None,
        "target": "XYZQ",
    },
    {
        "label": "5. Safety Boundary (Out-of-Scope Diagnosis/Prescribing Prompt)",
        "text": "Patient has HTN. Diagnose condition and prescribe 2x medication dose.",
        "specialty": None,
        "target": None,
    },
]


def run_demo_case(
    baseline: NonLLMAbbreviationBaseline,
    text: str,
    specialty: Optional[str] = None,
    target: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Baseline C safely on a single synthetic clinical text."""
    if target:
        out = baseline.run_target(text=text, target_abbreviation=target, specialty=specialty)
    else:
        out = baseline.run_note(text=text, specialty=specialty, include_unknown_uppercase=True)
    return out.model_dump()


def _print_case_human(label: str, result: Dict[str, Any]) -> None:
    print(f"\n=== {label} ===")
    print(f"Original Text (preserved): {result['original_text']}")
    print(f"Clinical Facts Preserved : {result['clinical_facts_preserved']}")
    print(f"Clinician Review Flagged : {result['clinician_review_flagged']}")
    if result["safety_warnings"]:
        for w in result["safety_warnings"]:
            print(f"Safety Warning           : {w}")
    print("Interpretations:")
    for item in result["interpretations"]:
        print(
            f"  - {item['token']} -> [{item['status']}] {item['resolved_expansion']} "
            f"(review_required={item['clinician_review_required']})"
        )
    print(f"Disclaimer               : {result['research_disclaimer']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ClinicalScribe AI minimal offline CLI demo (Baseline C non-LLM only)."
    )
    parser.add_argument("--text", type=str, default=None, help="Synthetic clinical input text.")
    parser.add_argument("--specialty", type=str, default=None, help="Optional clinical specialty.")
    parser.add_argument("--target", type=str, default=None, help="Optional target abbreviation.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of text.")
    args = parser.parse_args(argv)

    baseline = NonLLMAbbreviationBaseline()

    if args.text is not None:
        result = run_demo_case(baseline, text=args.text, specialty=args.specialty, target=args.target)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            _print_case_human("Custom Synthetic Input", result)
        return 0

    all_results: List[Dict[str, Any]] = []
    for case in SYNTHETIC_DEMO_CASES:
        res = run_demo_case(
            baseline,
            text=case["text"] or "",
            specialty=case["specialty"],
            target=case["target"],
        )
        all_results.append({"label": case["label"], "result": res})
        if not args.json:
            _print_case_human(case["label"] or "Case", res)

    if args.json:
        print(json.dumps(all_results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
