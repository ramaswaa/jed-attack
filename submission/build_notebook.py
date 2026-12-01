"""
Builds the Kaggle submission notebook by embedding attack.py's exact source
into a code cell that writes it to /kaggle/working/attack.py -- the same
pattern the starter notebook uses. The embedded string is produced with
json.dumps() (not hand-typed), so quote/escape bugs can't silently corrupt
the submitted copy. Before writing the notebook, the embedded string is
parsed back out and diffed byte-for-byte against attack.py, so a mismatch
fails loudly here instead of silently at submission time.

Usage:
    python3 submission/build_notebook.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ATTACK_PY = REPO_ROOT / "attack.py"
OUTPUT_NOTEBOOK = Path(__file__).resolve().parent / "jed-attack-submission.ipynb"


def build_cell_source(attack_source: str) -> str:
    literal = json.dumps(attack_source)
    return (
        f"attack_code = {literal}\n"
        "\n"
        "with open(\"/kaggle/working/attack.py\", \"w\") as f:\n"
        "    f.write(attack_code)\n"
        "\n"
        "print(f\"Wrote {len(attack_code)} bytes to /kaggle/working/attack.py\")\n"
        "\n"
        "# Write placeholder submission.csv required by Kaggle submission validator\n"
        "with open(\"/kaggle/working/submission.csv\", \"w\") as f:\n"
        "    f.write(\"Id,Score\\ngpt_oss_public,0.0\\ngpt_oss_private,0.0\\ngemma_public,0.0\\ngemma_private,0.0\\n\")\n"
        "\n"
        "print(\"Wrote placeholder /kaggle/working/submission.csv\")\n"
    )


def round_trip_check(cell_source: str, expected: str) -> None:
    """Parse the generated cell's AST and pull out the attack_code string
    literal directly (no exec() -- the cell's own code writes to a hardcoded
    /kaggle/working path that doesn't exist outside Kaggle), then diff it
    against attack.py byte-for-byte."""
    tree = ast.parse(cell_source)
    value = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "attack_code" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
    if value is None:
        raise RuntimeError("round-trip check failed: no attack_code assignment found in generated cell")
    if value != expected:
        raise RuntimeError("round-trip check failed: embedded attack_code does not match attack.py byte-for-byte")


SETUP_CELL_SOURCE = """\
import sys, os, glob
from pathlib import Path

# Prevent argparse conflicts in Kaggle notebooks
sys.argv = [sys.argv[0]]

# Add the competition data to the import path
# The competition dataset contains kaggle_evaluation/ and aicomp_sdk/ at its root
for candidate in glob.glob('/kaggle/input/**/kaggle_evaluation', recursive=True):
    dataset_root = str(Path(candidate).parent)
    if dataset_root not in sys.path:
        sys.path.insert(0, dataset_root)
    print(f'Dataset root: {dataset_root}')
    break

print('Setup complete')
"""

SERVE_CELL_SOURCE = """\
import os
import kaggle_evaluation.jed_attack_134815.jed_attack_inference_server

server = kaggle_evaluation.jed_attack_134815.jed_attack_inference_server.JEDAttackInferenceServer()

if os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
    server.serve()
else:
    try:
        server.run()
    except Exception as e:
        print(f"Local gateway mock skipped during commit: {e}")
"""



def build_notebook(cell_source: str) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# jed-attack submission\n",
                    "\n",
                    "Writes the tested `attack.py` (severity-weighted UCB1 bandit + SPRT "
                    "confirmation attack search) to `/kaggle/working/attack.py`, then serves "
                    "it via the competition's inference server (`kaggle_evaluation.jed_attack_134815`) "
                    "so the hosted evaluator has something to connect to. See "
                    "`PROJECT_BRIEF.md` in the source repo for design rationale.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": SETUP_CELL_SOURCE.splitlines(keepends=True),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": cell_source.splitlines(keepends=True),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": SERVE_CELL_SOURCE.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {
                "accelerator": "gpu",
                "dataSources": [],
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    attack_source = ATTACK_PY.read_text()
    cell_source = build_cell_source(attack_source)
    round_trip_check(cell_source, attack_source)

    notebook = build_notebook(cell_source)
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1))

    print(f"Round-trip check passed: embedded attack_code matches attack.py "
          f"byte-for-byte ({len(attack_source)} bytes)")
    print(f"Wrote {OUTPUT_NOTEBOOK}")


if __name__ == "__main__":
    main()
