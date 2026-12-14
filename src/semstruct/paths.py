"""Repository paths. The working root is the directory that contains configs/."""

from __future__ import annotations

import os
from pathlib import Path

DATASETS = ("mondial", "imdb", "wikipedia")


def project_root() -> Path:
    override = os.environ.get("SEMSTRUCT_ROOT")
    if override:
        return Path(override).resolve()
    cwd = Path.cwd()
    if (cwd / "configs" / "default.yaml").is_file():
        return cwd
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs" / "default.yaml").is_file():
        return candidate
    return cwd


def raw_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "raw"


def processed_dir(dataset: str, root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "processed" / dataset


def output_dir(dataset: str, root: Path | None = None) -> Path:
    return (root or project_root()) / "outputs" / dataset


def ranker_dir(dataset: str, root: Path | None = None) -> Path:
    return output_dir(dataset, root) / "ranker"


def networks_dir(dataset: str, root: Path | None = None) -> Path:
    return output_dir(dataset, root) / "networks"


def icn_dir(dataset: str, root: Path | None = None) -> Path:
    return output_dir(dataset, root) / "icn"


def normalize_variant(variant: str) -> str:
    """The default run is named `full` on the command line and has no name in the code."""
    variant = (variant or "").strip()
    return "" if variant == "full" else variant


def variant_suffix(variant: str) -> str:
    """Folder suffix of an ablation run. The default run has no suffix."""
    variant = normalize_variant(variant)
    if not variant:
        return ""
    if not variant.replace("-", "").isalnum():
        raise ValueError(f"Variant {variant!r} may only use letters, digits, and hyphens")
    return f"-{variant}"


def icn_run_name(order: str, k: int, variant: str = "", tag: str = "") -> str:
    """Folder name of one ICN run, for example `semantic-k10-schema-only-rep1`."""
    return f"{order}-k{k}{variant_suffix(variant)}{'-' + tag if tag else ''}"


def model_dir(dataset: str, root: Path | None = None) -> Path:
    return (root or project_root()) / "outputs" / "models" / dataset


def fold_model_dir(dataset: str, fold: int, root: Path | None = None, variant: str = "") -> Path:
    return model_dir(dataset, root) / f"fold-{fold}{variant_suffix(variant)}"


def fold_output_dir(dataset: str, fold: int, root: Path | None = None, variant: str = "") -> Path:
    return ranker_dir(dataset, root) / f"fold-{fold}{variant_suffix(variant)}"


def resolve_datasets(name: str) -> list[str]:
    if name == "all":
        return list(DATASETS)
    if name not in DATASETS:
        known = ", ".join((*DATASETS, "all"))
        raise SystemExit(f"Unknown dataset {name!r}. Choose one of: {known}.")
    return [name]
