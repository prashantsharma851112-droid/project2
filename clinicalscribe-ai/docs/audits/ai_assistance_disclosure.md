# AI Assistance Disclosure — ClinicalScribe AI

## Scope of AI Assistance

AI coding and writing assistance was used during the development of `clinicalscribe-ai` for:
- **Development Support & Code Drafting:** Scaffolding Python modules, configuration loaders, data cleaning/deduplication/splitting utilities, Baseline C dictionary/context/safety rule components, evaluation runners, and CLI demo scripts.
- **Code Review & Debugging:** Identifying and resolving issues discovered during verification (e.g., `medal.py` loading incompatibility on Hugging Face Datasets Server, cross-specialty MTSamples leakage, `is_4bit_quantized` string-matching edge case, self-comparison defects in Colab helper checks, and incomplete-run export guards).
- **Documentation & Evaluation Workflow Assistance:** Drafting technical audit reports, Colab execution guides, annotation guidelines, the model card, the four-page technical report, and unit test suites.

## Student Responsibility & Verification

- No AI tool was permitted to fabricate model training runs, GPU/VRAM benchmarks, accuracy scores, or clinical validation claims.
- All test results (`pytest`), dataset counts, hash checks, and Baseline C measurements reported in the submission were executed directly on local project files and verified by the student.
- The student remains solely responsible for reviewing, understanding, validating, and submitting all project artifacts.
