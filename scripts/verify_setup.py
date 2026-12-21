#!/usr/bin/env python3
"""Check local data, metadata, and Python dependencies required by the pipeline."""
from __future__ import annotations
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def count_files(path: Path, pattern: str = "*") -> int:
    return sum(1 for _ in path.rglob(pattern)) if path.exists() else 0

def main() -> int:
    failures = []
    warnings = []
    print(f"project root: {ROOT}")
    print("\n[1] Python dependencies")
    for mod in ["numpy", "scipy", "sklearn", "torch", "torchvision", "timm", "wilds", "PIL", "yaml", "tqdm", "pandas", "matplotlib"]:
        try:
            m = importlib.import_module(mod)
            print(f"  OK   {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:
            print(f"  FAIL {mod}: {exc}")
            failures.append(f"python module missing: {mod}")

    print("\n[2] Tracked metadata / configs")
    required_files = [
        "config/underpressure/layout.json",
        "config/underpressure/layout_arrays.npz",
        "config/underpressure/subjects.csv",
        "experiments/subject_specificity_pilot/session_manifest.csv",
        "experiments/posture_benchmark/labels/selfcollected_actions.json",
        "data/selfcollected/tactile_config/foot_sensor_layout/leftfoot_dots.csv",
        "data/selfcollected/tactile_config/foot_sensor_layout/rightfoot_dots.csv",
        "DomainBed/domainbed/tactile_sequence_data.py",
        "DomainBed/domainbed/tactile_sequence_specs.py",
        "DomainBed/domainbed/tactile_sequence_physics.py",
        "DomainBed/domainbed/configs/tactile_sequence_components.json",
    ]
    for rel in required_files:
        if (ROOT / rel).exists():
            print(f"  OK   {rel}")
        else:
            print(f"  FAIL {rel}")
            failures.append(f"missing file: {rel}")

    print("\n[3] Datasets")
    self_canon = ROOT / "data/selfcollected/tactile_canonical_v31"
    n_self = count_files(self_canon, "*.npz")
    if n_self == 626:
        print(f"  OK   selfcollected canonical npz: {n_self}")
    else:
        print(f"  MISS selfcollected canonical npz: {n_self} (expected 626; transfer internal data, see SETUP.md)")
        failures.append("selfcollected tactile_canonical_v31 missing/incomplete")

    mp = ROOT / "data/moveport/extracted"
    n_mp = sum(1 for p in mp.glob("[0-9]*") if p.is_dir()) if mp.exists() else 0
    if n_mp == 25:
        print(f"  OK   MovePort subject dirs: {n_mp}")
    else:
        print(f"  MISS MovePort subject dirs: {n_mp} (expected 25; see SETUP.md)")
        failures.append("moveport extracted missing/incomplete")

    up = ROOT / "data/underpressure/processed_v1"
    n_up = count_files(up, "*.npz")
    if n_up == 218 and (up / "index.csv").exists():
        print(f"  OK   UnderPressure processed npz: {n_up}, index.csv present")
    else:
        print(f"  MISS UnderPressure processed: npz={n_up} (expected 218), index.csv={(up / 'index.csv').exists()}; see SETUP.md")
        failures.append("underpressure processed_v1 missing/incomplete")

    if (ROOT / "data/step2motion/data").exists():
        print("  INFO Step2Motion present (optional; not used by current DomainBed pipeline)")
    else:
        print("  INFO Step2Motion absent (optional)")

    print("\n[4] Optional caches (regenerate with DomainBed scripts)")
    for rel in ["data/domainbed_tactile_full_sequence"]:
        p = ROOT / rel
        print(f"  {'OK  ' if p.exists() else 'INFO'} {rel}")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(" -", w)
    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for f in failures:
            print(" -", f)
        return 1
    print("\nAll required components present.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
