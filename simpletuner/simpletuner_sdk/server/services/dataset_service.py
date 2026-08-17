"""Dataset-related helpers shared across routes and services."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

from ..utils.paths import get_config_directory, get_simpletuner_root, resolve_config_path
from .config_store import ConfigStore
from .dataset_plan import DatasetPlanStore
from .webui_state import WebUIStateStore


def _huggingface_value(dataset: Mapping[str, Any], key: str, *aliases: str, default: Any = None) -> Any:
    block = dataset.get("huggingface")
    block = block if isinstance(block, Mapping) else {}
    for candidate in (key, *aliases):
        if candidate in block and block[candidate] is not None:
            return block[candidate]
    for candidate in (key, *aliases):
        if candidate in dataset and dataset[candidate] is not None:
            return dataset[candidate]
    return default


def _positive_integer(value: Any) -> Optional[int]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    parsed = int(numeric)
    return parsed if parsed > 0 else None


def _positive_number(value: Any) -> Optional[float]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _boolean(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "on"}
    return bool(value)


def project_huggingface_streaming_manifest(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a public-safe, read-only projection of one dataset's manifest state."""

    from simpletuner.helpers.data_backend.huggingface_manifest import (
        StreamingManifest,
        StreamingManifestCorruptionError,
        StreamingManifestSpec,
    )

    enabled = _boolean(_huggingface_value(dataset, "streaming", default=False))
    if str(dataset.get("type") or "").lower() != "huggingface" or not enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "configuration_valid": True,
            "cache_state": "disabled",
            "message": "Bounded Hugging Face streaming is disabled.",
        }

    dataset_name = str(dataset.get("dataset_name") or "").strip()
    dataset_config_name = _huggingface_value(
        dataset, "dataset_config_name", "config_name", "subset", "dataset_config"
    )
    dataset_config_name = str(dataset_config_name).strip() if dataset_config_name not in (None, "") else None
    split = str(dataset.get("split") or "train").strip()
    revision = dataset.get("revision")
    revision = str(revision).strip() if revision not in (None, "") else None
    image_column = str(dataset.get("image_column") or "image").strip()
    seed_value = _huggingface_value(dataset, "streaming_seed", default=0)
    try:
        numeric_seed = float(seed_value)
        seed = int(numeric_seed) if math.isfinite(numeric_seed) and numeric_seed.is_integer() else -1
    except (TypeError, ValueError):
        seed = -1
    sample_limit = _positive_integer(_huggingface_value(dataset, "streaming_manifest_sample_limit"))
    time_limit = _positive_number(_huggingface_value(dataset, "streaming_manifest_time_limit_seconds"))
    refresh = str(
        _huggingface_value(dataset, "streaming_manifest_refresh", default="if-stale") or "if-stale"
    ).strip()
    configured_manifest_path = _huggingface_value(dataset, "streaming_manifest_path")

    errors = []
    if not dataset_name:
        errors.append("dataset name")
    if seed < 0:
        errors.append("non-negative streaming seed")
    if refresh not in {"reuse", "if-stale", "always"}:
        errors.append("valid refresh policy")
    if sample_limit is None and time_limit is None and not (refresh == "reuse" and configured_manifest_path):
        errors.append("sample or time bound, or an explicit reusable manifest")

    dataset_id = str(dataset.get("id") or "dataset")
    if configured_manifest_path:
        manifest_path = Path(str(configured_manifest_path)).expanduser()
        path_source = "configured"
    else:
        cache_dir = _huggingface_value(dataset, "cache_dir", "huggingface_cache_dir")
        cache_root = Path(str(cache_dir)).expanduser() if cache_dir else Path("cache") / "huggingface" / dataset_id
        manifest_path = cache_root / "streaming-manifest-v1.json"
        path_source = "projected"

    base = {
        "enabled": True,
        "configuration_valid": not errors,
        "path": str(manifest_path),
        "path_source": path_source,
        "sample_limit": sample_limit,
        "time_limit_seconds": time_limit,
        "seed": seed,
        "refresh": refresh,
    }
    if errors:
        return {
            **base,
            "status": "configuration_required",
            "cache_state": "unavailable",
            "message": "Configure " + ", ".join(errors) + ".",
        }

    try:
        expected = StreamingManifestSpec(
            dataset_name=dataset_name,
            dataset_config_name=dataset_config_name,
            split=split,
            revision=revision,
            seed=seed,
            sample_limit=sample_limit,
            time_limit_seconds=time_limit,
            image_column=image_column,
        )
    except ValueError as exc:
        return {
            **base,
            "configuration_valid": False,
            "status": "configuration_required",
            "cache_state": "unavailable",
            "message": str(exc),
        }

    if not manifest_path.is_file():
        return {
            **base,
            "status": "preflight_required",
            "cache_state": "missing",
            "identity_matches": None,
            "message": "Manifest is configured but has not been built; run the dataset scan/preflight.",
        }
    try:
        manifest = StreamingManifest.load(manifest_path)
    except (OSError, StreamingManifestCorruptionError, ValueError) as exc:
        return {
            **base,
            "status": "error",
            "cache_state": "corrupt",
            "identity_matches": False,
            "message": f"Manifest cannot be reused: {exc}",
        }

    identity_matches = manifest.spec_fingerprint == expected.spec_fingerprint()
    if not identity_matches:
        return {
            **base,
            "status": "stale",
            "cache_state": "stale",
            "identity_matches": False,
            "entry_count": len(manifest.entries),
            "message": "Manifest identity does not match the current dataset settings; rebuild it.",
        }
    return {
        **base,
        "status": "ready",
        "cache_state": "ready",
        "identity_matches": True,
        "entry_count": len(manifest.entries),
        "stop_reason": manifest.stop_reason,
        "message": f"Manifest is ready with {len(manifest.entries)} bounded samples.",
    }


def inspect_huggingface_streaming_project(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Inspect the active dataset plan for Projects readiness without returning credentials."""

    reference = config.get("data_backend_config") or config.get("--data_backend_config")
    if not reference:
        return {"enabled": False, "plan_status": "not_configured", "datasets": []}

    if isinstance(reference, list):
        datasets = reference
        plan_path = None
    else:
        try:
            resolved = resolve_config_path(str(reference), check_cwd_first=True)
        except Exception:
            resolved = None
        plan_path = Path(resolved) if resolved else Path(str(reference)).expanduser()
        if not plan_path.is_file():
            return {"enabled": True, "plan_status": "missing", "datasets": []}
        try:
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"enabled": True, "plan_status": "invalid", "datasets": []}
        datasets = payload.get("datasets") if isinstance(payload, Mapping) else payload

    if not isinstance(datasets, list):
        return {"enabled": True, "plan_status": "invalid", "datasets": []}

    projections = []
    for dataset in datasets:
        if not isinstance(dataset, Mapping):
            continue
        projection = project_huggingface_streaming_manifest(dataset)
        if not projection.get("enabled"):
            continue
        projections.append({"id": str(dataset.get("id") or "dataset"), **projection})
    return {
        "enabled": bool(projections),
        "plan_status": "ready",
        "plan_path": str(plan_path) if plan_path is not None else None,
        "datasets": projections,
    }


def _get_config_store(config_type: str = "model") -> ConfigStore:
    """Get a ConfigStore instance that respects user's configured configs_dir."""
    try:
        defaults = WebUIStateStore().load_defaults()
        if defaults.configs_dir:
            expanded_dir = Path(defaults.configs_dir).expanduser()
            return ConfigStore(config_dir=expanded_dir, config_type=config_type)
    except Exception:
        pass
    return ConfigStore(config_type=config_type)


def _format_dataset_path(path: Path) -> str:
    """Return a dataset path string relative to the project root when possible."""
    resolved = path.expanduser().resolve(strict=False)
    try:
        return str(resolved.relative_to(get_simpletuner_root()))
    except ValueError:
        return str(resolved)


def _normalise_dataset_path(
    resolved: Path,
    configs_dir: Optional[str] = None,
    extra_roots: Optional[Iterable[Path]] = None,
) -> str:
    """Return a normalised dataset path preferring relative paths within known config roots."""

    candidate_roots: List[Path] = []

    def _add_candidate(raw: Optional[Path | str]) -> None:
        if not raw:
            return
        try:
            candidate = Path(raw).expanduser().resolve(strict=False)
        except Exception:
            candidate = Path(raw).expanduser()
        if candidate not in candidate_roots:
            candidate_roots.append(candidate)

    _add_candidate(configs_dir)

    if extra_roots:
        for root in extra_roots:
            _add_candidate(root)

    for root in sorted(candidate_roots, key=lambda p: len(str(p)), reverse=True):
        try:
            relative = resolved.relative_to(root)
            posix = relative.as_posix()
            if posix and posix != ".":
                return posix
            return resolved.name
        except ValueError:
            continue

    return _format_dataset_path(resolved)


def normalize_dataset_config_value(
    value: Optional[str],
    configs_dir: Optional[str] = None,
) -> Optional[str]:
    """Return a canonical dataset config string that matches selector option values."""

    if not value:
        return value

    extra_roots: List[Path] = []
    try:
        dataset_plan_root = DatasetPlanStore().path.parent
        extra_roots.append(dataset_plan_root)
    except Exception:
        pass
    try:
        extra_roots.append(Path(get_config_directory()).expanduser())
    except Exception:
        pass
    try:
        extra_roots.append(Path(get_simpletuner_root()).expanduser())
    except Exception:
        pass

    try:
        resolved = resolve_config_path(value, config_dir=configs_dir, check_cwd_first=True)
    except Exception:
        resolved = None

    if resolved:
        return _normalise_dataset_path(Path(resolved), configs_dir=configs_dir, extra_roots=extra_roots)

    if configs_dir:
        try:
            config_basename = Path(configs_dir).expanduser().name
            parts = Path(value).parts
            if parts and parts[0] == config_basename and len(parts) > 1:
                trimmed = Path(*parts[1:])
                try:
                    resolved_trimmed = resolve_config_path(trimmed, config_dir=configs_dir, check_cwd_first=True)
                except Exception:
                    resolved_trimmed = None
                if resolved_trimmed:
                    return _normalise_dataset_path(Path(resolved_trimmed), configs_dir=configs_dir, extra_roots=extra_roots)
                return trimmed.as_posix()
        except Exception:
            pass

    return value


def build_data_backend_choices() -> List[Dict[str, str]]:
    """Collect available dataset configuration candidates for selection widgets."""

    config_roots: Set[Path] = set()
    options: Dict[str, Dict[str, str]] = {}
    option_priorities: Dict[str, int] = {}
    workspace_config_root: Optional[Path] = None

    # Detect workspace config root FIRST before setting default paths
    try:
        defaults = WebUIStateStore().load_defaults()
        if defaults.configs_dir:
            base = Path(defaults.configs_dir).expanduser()
            try:
                workspace_config_root = base.resolve(strict=False)
            except Exception:
                workspace_config_root = base
    except Exception:
        pass

    try:
        simpletuner_root = Path(get_simpletuner_root()).expanduser().resolve(strict=False)
    except Exception:
        simpletuner_root = None

    # Only use project config root if no workspace is configured
    project_config_root: Optional[Path] = None
    if not workspace_config_root and simpletuner_root is not None:
        candidate_project_root = simpletuner_root.parent / "config"
        try:
            resolved_candidate = candidate_project_root.expanduser().resolve(strict=False)
            if resolved_candidate.exists():
                project_config_root = resolved_candidate
        except Exception:
            pass

    # Only use SimpleTuner's default config directory if no workspace is configured
    default_config_root: Optional[Path] = None
    if not workspace_config_root:
        try:
            default_config_root = Path(get_config_directory()).expanduser().resolve(strict=False)
        except Exception:
            default_config_root = None

    def _is_under(path: Path, root: Optional[Path]) -> bool:
        if not root:
            return False
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _compute_priority(resolved: Path) -> int:
        if workspace_config_root and _is_under(resolved, workspace_config_root):
            return 3
        if project_config_root and _is_under(resolved, project_config_root):
            return 2
        if default_config_root and _is_under(resolved, default_config_root):
            return 1
        return 2

    def _add_config_root(raw_path: Optional[Path]) -> None:
        if not raw_path:
            return
        try:
            candidate = Path(raw_path).expanduser().resolve(strict=False)
        except Exception:
            candidate = Path(raw_path).expanduser()
        config_roots.add(candidate)

    def _relative_to_config_roots(path: Path) -> str:
        for root in sorted(config_roots, key=lambda p: len(str(p)), reverse=True):
            try:
                return str(path.relative_to(root))
            except ValueError:
                continue
        try:
            default_root = Path(get_config_directory()).expanduser().resolve(strict=False)
            return str(path.relative_to(default_root))
        except Exception:
            pass
        try:
            project_root = Path(get_simpletuner_root()).expanduser().resolve(strict=False)
            return str(path.relative_to(project_root))
        except Exception:
            pass
        return path.name

    def _extract_environment_name(path: Path) -> Optional[str]:
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                metadata = data.get("_metadata")
                if isinstance(metadata, dict):
                    name = metadata.get("name")
                    if isinstance(name, str) and name.strip():
                        return name.strip()
        except Exception:
            return None
        return None

    def _register_path(
        path: Path,
        env_name: Optional[str] = None,
    ) -> None:
        if not path:
            return
        resolved = path.expanduser().resolve(strict=False)
        value = _normalise_dataset_path(
            resolved,
            configs_dir=str(workspace_config_root) if workspace_config_root else None,
            extra_roots=config_roots,
        )

        rel_path = _relative_to_config_roots(resolved)
        rel_path_path = Path(rel_path)
        parent_segment = rel_path_path.parent if rel_path_path.parent != Path(".") else None

        environment = env_name or _extract_environment_name(resolved) or resolved.stem
        if not env_name and parent_segment:
            environment = parent_segment.name

        display_key = f"{(environment or '').strip().lower()}|{rel_path.lower()}"
        priority = _compute_priority(resolved)
        existing_priority = option_priorities.get(display_key)

        if existing_priority is not None and priority <= existing_priority:
            return

        options[display_key] = {
            "value": value,
            "environment": environment,
            "path": rel_path,
        }
        option_priorities[display_key] = priority

    candidate_dirs: Set[Path] = set()

    def _add_candidate_dir(raw_path: Optional[Path]) -> None:
        if not raw_path:
            return
        try:
            candidate = Path(raw_path).expanduser()
        except Exception:
            return

        try:
            resolved_candidate = candidate.resolve(strict=False)
        except Exception:
            resolved_candidate = candidate

        candidate_dirs.add(resolved_candidate)
        _add_config_root(resolved_candidate)

    # Include user-configured workspace directory (already detected at top)
    if workspace_config_root:
        _add_candidate_dir(workspace_config_root)

    # Include ConfigStore-managed dataloader configs and directory
    try:
        dataloader_store = _get_config_store(config_type="dataloader")
        # Only add dataloader store config dir if it matches workspace or no workspace is configured
        dataloader_config_path = Path(dataloader_store.config_dir).resolve()
        if (
            not workspace_config_root
            or dataloader_config_path == workspace_config_root
            or dataloader_config_path.parent == workspace_config_root
        ):
            _add_candidate_dir(dataloader_config_path)
        for metadata in dataloader_store.list_configs():
            name = metadata.get("name")
            if not name:
                continue
            try:
                path = dataloader_store._get_config_path(name)
            except Exception:
                continue
            if not path or not path.exists():
                continue

            _register_path(path, env_name=str(name))
    except Exception:
        pass

    # Include dataset plan store path (global plan)
    try:
        dataset_plan_store = DatasetPlanStore()
        dataset_plan_parent = dataset_plan_store.path.parent.resolve()
        # Only add dataset plan parent if it's the workspace or no workspace is configured
        if (
            not workspace_config_root
            or dataset_plan_parent == workspace_config_root
            or dataset_plan_parent.parent == workspace_config_root
        ):
            _add_candidate_dir(dataset_plan_parent)
        if dataset_plan_store.path.exists():
            _register_path(dataset_plan_store.path)
    except Exception:
        pass

    # Include paths referenced by active configuration
    try:
        model_store = _get_config_store()
        # Only add model store config dir if it's the workspace config root or if no workspace is configured
        model_config_path = Path(model_store.config_dir).resolve()
        if not workspace_config_root or model_config_path == workspace_config_root:
            _add_candidate_dir(model_config_path)
        active_name = model_store.get_active_config()
        if active_name:
            config, _ = model_store.load_config(active_name)
            backend_path = config.get("--data_backend_config") or config.get("data_backend_config")
            if backend_path:
                resolved = resolve_config_path(backend_path, config_dir=model_store.config_dir, check_cwd_first=True)
                if resolved and resolved.exists():
                    _register_path(resolved)
                    # Only add parent dir if it's not already under workspace config root
                    # (workspace will be scanned recursively anyway)
                    parent_dir = resolved.parent.resolve()
                    should_add_parent = True
                    if workspace_config_root:
                        try:
                            parent_dir.relative_to(workspace_config_root)
                            # Parent is under workspace, don't add separately
                            should_add_parent = False
                        except ValueError:
                            # Parent is not under workspace, add it
                            pass
                    if should_add_parent:
                        _add_candidate_dir(parent_dir)
    except Exception:
        pass

    # Include the default config directory under SimpleTuner installation
    # ONLY if no workspace config root is configured (to avoid showing example configs from source tree)
    if not workspace_config_root:
        try:
            _add_candidate_dir(Path(get_config_directory()))
        except Exception:
            pass

    # Discover dataset configs within the candidate directories
    # Only search recursively in known config directories, not CWD
    cwd = Path.cwd().resolve()

    # Determine what are "safe" config directories (not CWD or its random subdirs)
    safe_config_dirs = set()
    if workspace_config_root:
        safe_config_dirs.add(workspace_config_root.resolve())
    if project_config_root:
        safe_config_dirs.add(project_config_root.resolve())
    if default_config_root:
        safe_config_dirs.add(default_config_root.resolve())

    for directory in sorted(candidate_dirs):
        if not directory or not directory.exists():
            continue
        try:
            resolved_dir = directory.resolve()

            # Check if this directory is under one of the safe config roots
            is_safe = False
            for safe_root in safe_config_dirs:
                try:
                    resolved_dir.relative_to(safe_root)
                    is_safe = True
                    break
                except ValueError:
                    continue

            if is_safe:
                # Recursive search in safe config directories
                for path in directory.glob("**/multidatabackend*.json"):
                    _register_path(path)
            else:
                # For non-safe directories (like CWD or random paths from active config),
                # only do shallow search to avoid picking up test/example files
                # Direct files only
                for path in directory.glob("multidatabackend*.json"):
                    _register_path(path)
                # One level of subdirectories
                try:
                    for subdir in directory.iterdir():
                        if subdir.is_dir():
                            for path in subdir.glob("multidatabackend*.json"):
                                _register_path(path)
                except (PermissionError, OSError):
                    pass
        except Exception:
            continue

    if not options:
        return []

    entries = list(options.values())
    max_env_len = max(len(entry["environment"]) for entry in entries)

    for entry in entries:
        entry["label"] = f"{entry['environment']:<{max_env_len}} | {entry['path']}"

    entries.sort(key=lambda item: item["environment"].lower())
    return entries
