"""Canonical run paths for new SSL checkpoints and cross-domain results."""

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SSL_ENCODER_NAME = "encoder.pt"


def get_output_root() -> Path:
    if os.environ.get("HAR_OUTPUT_ROOT"):
        return Path(os.environ["HAR_OUTPUT_ROOT"]).expanduser().resolve()
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return Path("/kaggle/working")
    return PROJECT_ROOT


def run_component(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Invalid run/variant name: {value!r}")
    if "clean_train" in value.lower().replace("-", "_"):
        raise ValueError("Source train is the default; omit the legacy clean_train tag.")
    return value


def method_variant(method: str, variant: str = "") -> tuple[str, str]:
    if method in ("tstcc_swav", "tstcc_pcl"):
        family, baseline = "tstcc", method.removeprefix("tstcc_")
        return family, baseline if not variant else f"{baseline}_{run_component(variant)}"
    return run_component(method), run_component(variant or "base")


def temporal_variant(tc_type: str, aug_mode: str = "original") -> str:
    variant = {"transformer": "", "lstm": "tc_lstm", "contrastive_transformer": "tcct"}[tc_type]
    return "_".join(part for part in (variant, "fft" if aug_mode == "fft" else "") if part)


def ssl_checkpoint_name(method: str, backbone: str, dataset: str) -> str:
    """Historical filename used by legacy and staged direct-transfer inputs."""
    return f"{method}_{backbone}_encoder_pretrained_{dataset}.pt"


def ssl_checkpoint_dir(output_root, method, dataset, backbone, tag="", *, variant="") -> Path:
    family, variant = method_variant(method, variant)
    return (Path(output_root) / "checkpoints" / "ssl_pretrain" / family / variant
            / run_component(backbone) / run_component(dataset) / run_component(tag or "default"))


def ssl_checkpoint_path(output_root, method, dataset, backbone, tag="", *, variant="") -> Path:
    return ssl_checkpoint_dir(output_root, method, dataset, backbone, tag, variant=variant) / SSL_ENCODER_NAME


def legacy_ssl_checkpoint_path(output_root, method, dataset, backbone, tag="") -> Path:
    folder = f"{backbone}_{tag}" if tag else backbone
    return (Path(output_root) / "checkpoints" / "ssl_pretrain" / method / dataset
            / folder / ssl_checkpoint_name(method, backbone, dataset))


def cross_k_shot_dir(output_root, source, target, method, backbone, eval_run, *, variant="") -> Path:
    family, variant = method_variant(method, variant)
    pair = f"{run_component(source)}_to_{run_component(target)}"
    return (Path(output_root) / "outputs_evaluation" / "cross_k_shot" / pair
            / family / variant / run_component(backbone) / run_component(eval_run))

def cross_summary_paths(root: Path):
    """Yield summary path and coordinates for both current and historical reports."""
    for path in sorted(root.rglob("summary*.json")):
        parts = path.relative_to(root).parts
        if len(parts) == 8 and path.name == "summary.json":
            pair, method, variant, backbone, run, shot, _mode, _ = parts
            if not shot.startswith("k") or not shot[1:].isdigit():
                continue
            shot = f"{int(shot[1:])}_shot"
        elif len(parts) == 6 and path.name.startswith("summary_"):
            method, backbone, pair, shot, _mode, _ = parts
            variant, run = "legacy", "legacy"
        else:
            continue
        if "_to_" in pair:
            yield path, method, variant, backbone, run, pair, shot
