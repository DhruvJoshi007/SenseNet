"""One command: unit tests, quick evaluation, demo export, summary.md.
Usage: python run_all.py [--full]   (--full runs 100 trials per cell instead of 10)"""
from __future__ import annotations

import json
import subprocess
import sys


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def main():
    full = "--full" in sys.argv
    sh("-m", "pytest", "-q")
    sh("evaluate.py", *([] if full else ["--quick"]))
    sh("evaluate.py", "--hard", "--no-sweeps", *([] if full else ["--quick"]))
    sh("ablation.py", "--trials", "100" if full else "10")
    sh("export_demo.py")
    sh("export_results.py")
    s = json.load(open("results/summary.json"))
    lines = ["# SenseNet run summary", "", "All numbers below are from results/ produced by this run (synthetic data).", ""]
    lines += [f"- **{k}**: {round(v, 3) if isinstance(v, float) else v}" for k, v in s.items()]
    open("summary.md", "w").write("\n".join(lines) + "\n")
    print("wrote summary.md")


if __name__ == "__main__":
    main()
