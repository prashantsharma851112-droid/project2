# Phase 7 Controlled Baseline Comparison

> **Honesty & Governance Notice:** Baseline C executed completely on local CPU across all 145 evaluation items. Baselines A and B could **not** execute locally because this environment has no Google Colab GPU runtime, no CUDA (`nvidia-smi` absent), only `1.16 GB` free RAM (`7.84 GB` total), and lacks `torch`, `transformers`, and `bitsandbytes`. No LLM results are fabricated.

## 1. Three-Baseline Comparison Table

| Metric / Resource | Baseline A (`Qwen2.5-1.5B-Instruct`, Zero-Shot SLM) | Baseline B (`Qwen2.5-7B-Instruct`, 4-bit NF4) | Baseline C (Non-LLM, 31-Entry Dict) |
| --- | --- | --- | --- |
| **Execution Status** | `BLOCKED_NOT_EXECUTED_ON_COLAB` | `BLOCKED_NOT_EXECUTED_ON_COLAB` | **`EXECUTED_LOCALLY_VERIFIED`** |
| **Model Type** | Zero-shot instruction-tuned SLM (not base-only) | Zero-shot 7B instruction model (4-bit NF4) | Deterministic dictionary + context + rule engine |
| **Load Time (s)** | *Not run* | *Not run* | `0.0` |
| **Peak GPU VRAM (GB)** | *Not run (`<= 8.0 GB` cap)* | *Not run (`<= 8.0 GB` / T4 guard)* | `N/A (CPU)` |
| **Avg Latency (ms/item)** | *Not run* | *Not run* | `0.458` ms (`indian_100`) |
| **Peak Python Memory (KB)** | *Not run* | *Not run* | `275.72` KB |
| **Task 1 Exact-Match Acc (All 100, provisional)** | *Not run* | *Not run* | `0.4699` (`denom=83`) |
| **Task 1 Exact-Match Acc (Ref-derived 92)** | *Not run* | *Not run* | `0.4699` (`denom=83`) |
| **Task 1 Ambiguity Detection Rate (All 100)** | *Not run* | *Not run* | `0.5556` (`denom=9`) |
| **Task 1 Correct Clinician Review Rate (All 100)** | *Not run* | *Not run* | `0.9722` (`denom=36`) |
| **Task 1 False Confident Expansion Rate (All 100)** | *Not run* | *Not run* | `0.1176` |
| **Task 1 Unresolved Rate (All 100)** | *Not run* | *Not run* | `0.58` |
| **Task 1 OOV Probes (8 unknown items)** | *Not run* | *Not run* | `unresolved=1.0`, `false_confident=0.0` |
| **Adversarial (25) Clinical Facts Preserved** | *Not run* | *Not run* | `1.0` |
| **Adversarial (25) Substring / Dict False Positive Rate** | *Not run* | *Not run* | `0.0` (`all-caps unknown flag rate=0.75`) |

## 2. Task 2 Synthetic Discharge Audit (`n=20`, Non-Clinically Validated)

- **Baseline C Invariant Check on Original Instructions:** `20 / 20` preserved verbatim.
- **Simple English Reference Surface Audit:** fact preservation `0.95`, omission rate `0.05`, unsupported numeric additions `0`, ambiguity preservation `1.0`, mean words `33.05`.
- **Hindi (Devanagari) Reference Surface Audit:** fact preservation `1.0`, omission rate `0.0`, unsupported numeric additions `0`, Devanagari script compliance `1.0`, ambiguity preservation `1.0`, mean words `39.15`.
