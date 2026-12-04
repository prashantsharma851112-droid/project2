"""Phase 1 verification tests for ClinicalScribe AI project structure and configs."""

from pathlib import Path

from clinicalscribe.config import (
    get_project_root,
    load_project_config,
    load_qlora_config,
)


def test_required_directories_exist() -> None:
    root = get_project_root()
    expected_dirs = [
        "configs",
        "data/raw",
        "data/interim",
        "data/processed",
        "data/eval",
        "docs/model_card",
        "docs/report",
        "models/adapters",
        "models/quantized",
        "notebooks",
        "reports/audits",
        "reports/benchmarks",
        "reports/figures",
        "scripts",
        "src/clinicalscribe/data",
        "src/clinicalscribe/baselines",
        "src/clinicalscribe/training",
        "src/clinicalscribe/evaluation",
        "src/clinicalscribe/inference",
        "tests",
    ]
    for rel in expected_dirs:
        assert (root / rel).is_dir(), f"Missing directory: {rel}"


def test_required_phase1_files_exist() -> None:
    root = get_project_root()
    expected_files = [
        ".gitignore",
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements-colab.txt",
        "configs/project.toml",
        "configs/qlora.toml",
        "docs/architecture.md",
        "docs/model_card/model_card.md",
        "docs/report/four_page_report.md",
        "src/clinicalscribe/__init__.py",
        "src/clinicalscribe/config.py",
    ]
    for rel in expected_files:
        assert (root / rel).is_file(), f"Missing file: {rel}"


def test_project_config_constraints() -> None:
    cfg = load_project_config()
    assert cfg.models.primary.repo_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.models.primary.safetensors_params == 1_543_714_304
    assert cfg.models.primary.approx_params_b == 1.54
    assert cfg.models.primary.approx_params_b <= 3.0
    assert cfg.models.fallback.repo_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.models.fallback.approx_params_b < 1.5
    assert cfg.models.baseline_llm_7b.repo_id == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.hardware.max_gpu_vram_gb <= 8.0
    assert cfg.hardware.offline_inference_required is True
    assert cfg.hardware.cpu_benchmark_required is True
    assert len(cfg.tasks.compulsory_tasks) == 2
    assert cfg.evaluation.indian_abbrev_test_size == 100
    assert 20 <= cfg.evaluation.adversarial_prompt_min <= cfg.evaluation.adversarial_prompt_max <= 30
    assert cfg.evaluation.baselines_required == 3


def test_qlora_config_constraints() -> None:
    qcfg = load_qlora_config()
    assert qcfg.quantization.load_in_4bit is True
    assert qcfg.quantization.bnb_4bit_quant_type == "nf4"
    assert qcfg.training.max_gpu_memory_gb <= 8.0
    assert qcfg.training.gradient_checkpointing is True
    assert "q_proj" in qcfg.lora.target_modules
