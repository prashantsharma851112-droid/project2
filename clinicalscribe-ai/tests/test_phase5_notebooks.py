"""Phase 5 validation tests for the three Google Colab baseline notebooks."""

import ast
import json
from pathlib import Path
from typing import Any, Dict

from clinicalscribe.config import get_project_root


NOTEBOOK_FILES = [
    "notebooks/01_base_slm_baseline.ipynb",
    "notebooks/02_open_7b_quantized_baseline.ipynb",
    "notebooks/03_non_llm_baseline.ipynb",
]


def _load_nb(rel_path: str) -> Dict[str, Any]:
    path = get_project_root() / rel_path
    assert path.is_file(), f"Missing notebook: {rel_path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _exec_notebook_code_cells(rel_path: str) -> Dict[str, Any]:
    nb = _load_nb(rel_path)
    ns: Dict[str, Any] = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        exec(compile(src, f"{rel_path}#cell_{idx}", "exec"), ns)
    return ns


def test_notebooks_are_valid_nbformat_json_and_ast_clean() -> None:
    for rel in NOTEBOOK_FILES:
        nb = _load_nb(rel)
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 10
        assert "kernelspec" in nb["metadata"]

        for idx, cell in enumerate(nb["cells"]):
            assert cell["cell_type"] in ("markdown", "code")
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"{rel}#cell_{idx}")


def test_notebooks_contain_all_ten_required_sections_and_safeguards() -> None:
    for rel in NOTEBOOK_FILES:
        nb = _load_nb(rel)
        full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
        for sec_num in range(1, 11):
            assert f"## {sec_num}." in full_text or f"## {sec_num} " in full_text, (
                f"Missing section {sec_num} in {rel}"
            )
        assert "LicenseGuard" in full_text
        assert "EvaluationSuiteRegistry" in full_text
        assert "*TBD" in full_text


def test_notebook_a_and_b_guarded_smoke_execution_without_downloads() -> None:
    ns_a = _exec_notebook_code_cells("notebooks/01_base_slm_baseline.ipynb")
    assert ns_a["PRIMARY_MODEL_ID"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert ns_a["FALLBACK_MODEL_ID"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert ns_a["MAX_ALLOWED_VRAM_GB"] == 8.0
    assert ns_a["RUN_MODEL_INFERENCE"] is False
    assert ns_a["isolation_report"].is_clean is True

    ns_b = _exec_notebook_code_cells("notebooks/02_open_7b_quantized_baseline.ipynb")
    assert ns_b["MODEL_7B_ID"] == "Qwen/Qwen2.5-7B-Instruct"
    assert ns_b["RUN_7B_INFERENCE"] is False
    assert ns_b["gpu_status"]["ready"] is False  # No CUDA GPU in local test env; aborts safely


def test_notebook_c_executes_phase4_baseline_end_to_end_on_smoke_fixture() -> None:
    ns_c = _exec_notebook_code_cells("notebooks/03_non_llm_baseline.ipynb")
    assert ns_c["safety_checks_passed"] is True
    assert ns_c["contam"].is_clean is True
    assert ns_c["registry"].indian_test_set_ready is False
    metrics = ns_c["smoke_metrics"]
    assert metrics.total_items == 4
    assert metrics.exact_match_accuracy == 1.0
    assert metrics.ambiguity_detection_rate == 1.0
    assert metrics.correct_clinician_review_rate == 1.0
    assert metrics.false_confident_expansion_rate == 0.0
