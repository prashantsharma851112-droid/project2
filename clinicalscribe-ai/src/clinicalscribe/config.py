"""Configuration loader and schema validation for ClinicalScribe AI."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


def get_project_root() -> Path:
    """Return the root directory of the clinicalscribe-ai repository."""
    return Path(__file__).resolve().parents[2]


class ModelSpec(BaseModel):
    """Specification and governance metadata for a candidate or baseline LLM."""

    repo_id: str
    safetensors_params: int = Field(gt=0)
    approx_params_b: float = Field(gt=0)
    preferred_threshold_b: Optional[float] = None
    max_allowed_b: Optional[float] = None
    license: str
    gated: bool
    quantization: Optional[str] = None
    note: str = ""


class ModelsConfig(BaseModel):
    primary: ModelSpec
    fallback: ModelSpec
    baseline_llm_7b: ModelSpec

    @model_validator(mode="after")
    def validate_model_constraints(self) -> "ModelsConfig":
        if self.primary.max_allowed_b is not None:
            if self.primary.approx_params_b > self.primary.max_allowed_b:
                raise ValueError(
                    f"Primary model {self.primary.repo_id} ({self.primary.approx_params_b}B) "
                    f"exceeds max_allowed_b ({self.primary.max_allowed_b}B)."
                )
        if self.fallback.approx_params_b >= 1.5:
            raise ValueError(
                f"Fallback model {self.fallback.repo_id} ({self.fallback.approx_params_b}B) "
                "must remain strictly < 1.5B."
            )
        return self


class HardwareConfig(BaseModel):
    max_gpu_vram_gb: float = Field(le=8.0)
    target_training_platform: str
    offline_inference_required: bool
    cpu_benchmark_required: bool


class TasksConfig(BaseModel):
    compulsory_tasks: List[str] = Field(min_length=2)
    supported_languages: List[str]
    devanagari_required: bool


class DatasetsConfig(BaseModel):
    medal_hf_mirror: str
    mtsamples_sources: List[str]
    require_provenance_audit: bool


class EvaluationConfig(BaseModel):
    indian_abbrev_test_size: int = Field(ge=100)
    adversarial_prompt_min: int = Field(ge=20)
    adversarial_prompt_max: int = Field(le=30)
    baselines_required: int = Field(ge=3)
    measure_hallucination: bool
    measure_omission: bool
    measure_cpu_latency: bool


class ProjectMetadata(BaseModel):
    name: str
    version: str
    random_seed: int


class ProjectConfig(BaseModel):
    """Top-level ClinicalScribe AI project configuration."""

    project: ProjectMetadata
    models: ModelsConfig
    hardware: HardwareConfig
    tasks: TasksConfig
    datasets: DatasetsConfig
    evaluation: EvaluationConfig


class QuantizationConfig(BaseModel):
    load_in_4bit: bool
    bnb_4bit_quant_type: str
    bnb_4bit_compute_dtype: str
    bnb_4bit_use_double_quant: bool


class LoraConfig(BaseModel):
    r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0.0, le=1.0)
    bias: str
    task_type: str
    target_modules: List[str] = Field(min_length=1)


class TrainingConfig(BaseModel):
    max_seq_length: int = Field(gt=0)
    per_device_train_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    lr_scheduler_type: str
    warmup_ratio: float = Field(ge=0.0, le=1.0)
    num_train_epochs: int = Field(gt=0)
    fp16: bool
    bf16: bool
    gradient_checkpointing: bool
    optim: str
    logging_steps: int = Field(gt=0)
    save_strategy: str
    eval_strategy: str
    seed: int
    max_gpu_memory_gb: float = Field(le=8.0)


class ExportConfig(BaseModel):
    quantized_format: str
    output_adapter_dir: str
    output_quantized_dir: str


class QLoRAConfig(BaseModel):
    """QLoRA 4-bit fine-tuning and export configuration."""

    quantization: QuantizationConfig
    lora: LoraConfig
    training: TrainingConfig
    export: ExportConfig


def _load_toml(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_project_config(path: Optional[Path] = None) -> ProjectConfig:
    """Load and validate project.toml."""
    config_path = path or (get_project_root() / "configs" / "project.toml")
    return ProjectConfig.model_validate(_load_toml(config_path))


def load_qlora_config(path: Optional[Path] = None) -> QLoRAConfig:
    """Load and validate qlora.toml."""
    config_path = path or (get_project_root() / "configs" / "qlora.toml")
    return QLoRAConfig.model_validate(_load_toml(config_path))
