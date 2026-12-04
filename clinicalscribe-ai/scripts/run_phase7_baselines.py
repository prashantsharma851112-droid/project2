"""Run Phase 7 controlled baseline evaluation (executes Baseline C + preflight for A & B)."""

from __future__ import annotations

from clinicalscribe.evaluation.phase7_runner import write_phase7_outputs


def main() -> None:
    outputs = write_phase7_outputs()
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
