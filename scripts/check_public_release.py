"""Check the code-only delivery against an explicit file allowlist."""

import ast
import json
from pathlib import Path


ALLOWED_FILES = {
    ".gitignore", "LICENSE", "README.md",
    "requirements.txt",
    # Inference and evaluation
    "evaluate.py", "evaluate_masks.py", "infer.py", "image_io.py", "metrics.py",
    # Training
    "datasets.py", "utils.py", "extract_features.py",
    "train_deepglobe.py", "train_halo.py",
    # Model package
    "modeling/__init__.py", "modeling/autoencoder.py", "modeling/dit.py",
    "modeling/loader.py", "modeling/solver.py",
    # Training-side flow matching modules
    "diffusion/__init__.py", "diffusion/flow_matching_loss_paper_gb.py",
    # Configurations
    "configs/regularflow_deepglobe.json", "configs/regularflow_halo_h.json",
    "configs/regularflow_halo_l.json",
    "configs/deepglobe.py", "configs/halo_h.py", "configs/halo_l.py",
    # Assets and tooling
    "resource/222.png", "scripts/check_public_release.py",
}


def main():
    root = Path(__file__).resolve().parents[1]
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    extra, missing = actual - ALLOWED_FILES, ALLOWED_FILES - actual
    if extra or missing:
        raise SystemExit(f"Package mismatch: extra={sorted(extra)}, missing={sorted(missing)}")
    for name in sorted(actual):
        path = root / name
        if path.is_symlink():
            raise SystemExit(f"Symlink is not allowed in the package: {name}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=name)
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
    print(f"PASS: {len(actual)} source/config/documentation files; no additional artifacts")


if __name__ == "__main__":
    main()
