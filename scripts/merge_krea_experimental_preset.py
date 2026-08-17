#!/usr/bin/env python3
"""Safely merge the versioned Krea experimental preset into an active config."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence


CRADIO_URI = "radio:c-radio_v4-h:adaptor=siglip2-g"
SAPIENS2_IDENTITY_REPO = "facebook/sapiens2-pretrain-1b"
SAPIENS2_IDENTITY_REVISION = "267ee98834051d5a25ccef32bddbe9748f701c28"
SAPIENS2_DENSE_TASKS = ("pose", "seg", "normal", "pointmap", "matting")
SAPIENS2_DENSE_ASSETS = {
    "pose": ("facebook/sapiens2-pose-1b", "f5fed8b97b99698d5eea1d14ff0855d0b4c3f000"),
    "seg": ("facebook/sapiens2-seg-1b", "60cf0b3584d68dccca9adb3b59677b72a5611378"),
    "normal": ("facebook/sapiens2-normal-1b", "3480505c6690732dfdc91e7078213dba14844ab3"),
    "pointmap": ("facebook/sapiens2-pointmap-1b", "54215eb82a4d9cbeabdc5c2c2e1b09086212e6f1"),
    "matting": ("facebook/sapiens2-matting-1b", "88b79074a58a0e2bb5befc00a237488c43cd94da"),
}
VERSIONED_PRESET = {
    "model_family": "krea2",
    "crepa_enabled": True,
    "crepa_feature_source": "encoder",
    "crepa_encoder": CRADIO_URI,
    "crepa_block_index": 8,
    "crepa_lambda": 0.5,
    "crepa_spatial_align": True,
    "crepa_encoder_image_size": 512,
    "crepa_use_backbone_features": False,
    "crepa_self_flow": False,
    "urepa_enabled": False,
    "sapiens2_identity_anchor_enabled": True,
    "sapiens2_identity_repo": SAPIENS2_IDENTITY_REPO,
    "sapiens2_identity_revision": SAPIENS2_IDENTITY_REVISION,
    "sapiens2_identity_weight": 0.05,
    "sapiens2_identity_start_step": 0,
    "sapiens2_identity_end_step": 0,
    "sapiens2_identity_every_n_steps": 10,
    "sapiens2_identity_ramp_start_step": 0,
    "sapiens2_identity_ramp_steps": 0,
    "sapiens2_identity_similarity_mode": "nearest",
    "sapiens2_identity_decode_mode": "tae",
    "sapiens2_identity_keep_loaded": False,
    "sapiens2_identity_max_reference_images": 64,
    "sapiens2_model_size": "1b",
    "sapiens2_dense_anchor_enabled": True,
    "sapiens2_dense_anchor_tasks": list(SAPIENS2_DENSE_TASKS),
    "sapiens2_dense_anchor_weight": 0.02,
    "sapiens2_dense_pose_weight": 0.5,
    "sapiens2_dense_seg_weight": 1.0,
    "sapiens2_dense_normal_weight": 1.0,
    "sapiens2_dense_pointmap_weight": 0.25,
    "sapiens2_dense_matting_weight": 0.25,
    "sapiens2_dense_start_step": 0,
    "sapiens2_dense_end_step": 0,
    "sapiens2_dense_every_n_steps": 8,
    "sapiens2_dense_strict_targets": True,
    "sapiens2_dense_predict_x0": True,
    "sapiens2_dense_decode_mode": "tae",
    "sapiens2_dense_keep_loaded": False,
    **{
        f"sapiens2_dense_{task}_{field}": SAPIENS2_DENSE_ASSETS[task][index]
        for task in SAPIENS2_DENSE_TASKS
        for index, field in enumerate(("repo", "revision"))
    },
}
EXPERIMENTAL_KEYS = tuple(key for key in VERSIONED_PRESET if key != "model_family")
LEGACY_KEYS_TO_REMOVE = ("crepa_model",)
DEFAULT_PRESET_PATH = (
    Path(__file__).resolve().parents[1] / "config/examples/krea2/krea2-peft-cradio-sapiens-v1.json"
)


@dataclass(frozen=True)
class ApplyResult:
    backup_path: Path | None
    changes: Mapping[str, str]


def _load_json_object(path: Path, *, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{label} does not exist.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc.msg}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one JSON object.")
    return payload


def _validate_preset(preset: Mapping) -> dict:
    expected_keys = {"model_family", *EXPERIMENTAL_KEYS}
    unexpected = set(preset) - expected_keys
    missing = expected_keys - set(preset)
    if unexpected:
        raise ValueError("Preset contains non-experimental configuration keys.")
    if missing:
        raise ValueError("Preset is missing required versioned experimental keys.")
    if preset["model_family"] != "krea2":
        raise ValueError("The experimental preset must target Krea 2.")
    if preset["crepa_enabled"] is not True:
        raise ValueError("The experimental preset must enable CREPA.")
    if preset["crepa_feature_source"] != "encoder":
        raise ValueError("The experimental preset must use an external CREPA encoder.")
    if preset["crepa_encoder"] != CRADIO_URI:
        raise ValueError(f"The experimental preset must use {CRADIO_URI}.")
    if preset["crepa_use_backbone_features"] is not False or preset["crepa_self_flow"] is not False:
        raise ValueError("The experimental preset cannot select internal CREPA feature sources.")
    if preset["urepa_enabled"] is not False:
        raise ValueError("The Krea 2 experimental preset must keep U-REPA disabled.")
    if preset["sapiens2_identity_anchor_enabled"] is not True:
        raise ValueError("The Krea 2 experimental preset must enable Sapiens2 identity anchoring.")
    if preset["sapiens2_identity_repo"] != SAPIENS2_IDENTITY_REPO:
        raise ValueError(f"The experimental preset must use {SAPIENS2_IDENTITY_REPO}.")
    if preset["sapiens2_model_size"] != "1b":
        raise ValueError("The experimental preset must use Sapiens2 1B assets.")
    if preset["sapiens2_dense_anchor_tasks"] != list(SAPIENS2_DENSE_TASKS):
        raise ValueError("The experimental preset must enable all five dense tasks in canonical order.")
    if any(type(preset[key]) is not type(expected) or preset[key] != expected for key, expected in VERSIONED_PRESET.items()):
        raise ValueError("The preset does not match this release's versioned values.")
    return dict(preset)


def load_preset(path: str | os.PathLike = DEFAULT_PRESET_PATH) -> dict:
    """Load and validate a public, Krea-only experimental preset."""
    return _validate_preset(_load_json_object(Path(path), label="Preset"))


def merge_preset(active_config: Mapping, preset: Mapping) -> tuple[dict, dict[str, str]]:
    """Return an allowlisted merge and a value-free change summary."""
    if active_config.get("model_family") != "krea2":
        raise ValueError("The active configuration must target Krea 2.")
    validated_preset = _validate_preset(preset)

    merged = copy.deepcopy(dict(active_config))
    changes: dict[str, str] = {}
    for key in EXPERIMENTAL_KEYS:
        value = copy.deepcopy(validated_preset[key])
        if merged.get(key) != value:
            merged[key] = value
            changes[key] = "changed"
    for key in LEGACY_KEYS_TO_REMOVE:
        if key in merged:
            del merged[key]
            changes[key] = "removed"
    return merged, changes


def _timestamp_suffix(timestamp: datetime | None) -> str:
    current = timestamp or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("Backup timestamps must be timezone-aware.")
    return current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def apply_preset(
    active_path: str | os.PathLike,
    preset_path: str | os.PathLike = DEFAULT_PRESET_PATH,
    *,
    timestamp: datetime | None = None,
) -> ApplyResult:
    """Back up and atomically replace an active config with the safe merge."""
    target = Path(active_path)
    active_config = _load_json_object(target, label="Active configuration")
    preset = load_preset(preset_path)
    merged, changes = merge_preset(active_config, preset)
    if not changes:
        return ApplyResult(backup_path=None, changes=changes)

    backup_path = target.with_name(f"{target.name}.backup-{_timestamp_suffix(timestamp)}")
    try:
        with backup_path.open("xb") as backup_file:
            with target.open("rb") as active_file:
                shutil.copyfileobj(active_file, backup_file)
            backup_file.flush()
            os.fsync(backup_file.fileno())
        shutil.copystat(target, backup_path)
    except FileExistsError as exc:
        raise ValueError("Refusing to overwrite an existing timestamped backup.") from exc

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(merged, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.chmod(temporary_path, stat.S_IMODE(target.stat().st_mode))
        os.replace(temporary_path, target)
        temporary_path = None
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return ApplyResult(backup_path=backup_path, changes=changes)


def render_redacted_diff(changes: Mapping[str, str]) -> str:
    """Render only public key names and value-free change markers."""
    if not changes:
        return "No experimental settings changed."
    lines = ["Experimental preset changes:"]
    lines.extend(f"  {key}: <{changes[key]}>" for key in sorted(changes))
    return "\n".join(lines)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active_config", help="Active SimpleTuner JSON configuration to update")
    parser.add_argument("--preset", default=str(DEFAULT_PRESET_PATH), help="Versioned public preset JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    result = apply_preset(args.active_config, args.preset)
    print(render_redacted_diff(result.changes))
    if result.backup_path is not None:
        print(f"Backup created: {result.backup_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
