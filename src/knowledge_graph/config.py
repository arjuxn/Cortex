
"""Centralised configuration management for Cortex."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_LOCAL_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.local.yaml"


@dataclass
class VaultConfig:
    path: str = ""
    watch_changes: bool = True
    watch_interval_seconds: float = 2.0
    watch_debounce_seconds: float = 2.0
    excluded_directories: list[str] = field(default_factory=lambda: [
        ".obsidian",
        ".git",
        ".trash",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
    ])


@dataclass
class AssistantConfig:
    provider: str = "ollama"
    model: str = "qwen3:4b"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.2
    request_timeout: int = 300


@dataclass
class RetrievalConfig:
    max_files: int = 10
    max_context_chars: int = 18000


@dataclass
class StorageConfig:
    directory: str = "data"


@dataclass
class AppConfig:
    project_root: Path
    config_path: Path
    vault: VaultConfig
    assistant: AssistantConfig
    retrieval: RetrievalConfig
    storage: StorageConfig

    @property
    def storage_directory(self) -> Path:
        path = Path(self.storage.directory).expanduser()

        if not path.is_absolute():
            path = self.project_root / path

        return path.resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    if not path.is_file():
        raise ValueError(f"Configuration path is not a file: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError("Configuration YAML must contain a dictionary.")

    return data


def _get_section(
    config: dict[str, Any],
    section: str,
) -> dict[str, Any]:
    value = config.get(section, {})

    if not isinstance(value, dict):
        raise ValueError(
            f"Configuration section '{section}' must be a mapping."
        )

    return value


def _merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge top-level configuration sections without mutating either input."""
    merged = dict(base)
    for section, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(section), dict):
            merged[section] = {**merged[section], **value}
        else:
            merged[section] = value
    return merged


def load_config(
    config_path: str | Path | None = None,
) -> AppConfig:
    """
    Load application configuration.

    Configuration priority:
    1. Environment variables
    2. YAML configuration
    3. Application defaults

    The vault location can be supplied using PKG_VAULT_PATH.
    """

    if config_path is None:
        # Keep repository defaults shareable while putting machine-specific paths
        # and UI edits in an ignored local override file.
        path = DEFAULT_LOCAL_CONFIG_PATH
        raw = _merge_config(
            _load_yaml(DEFAULT_CONFIG_PATH),
            _load_yaml(DEFAULT_LOCAL_CONFIG_PATH),
        )
    else:
        path = Path(config_path).expanduser().resolve()
        raw = _load_yaml(path)

    vault_data = _get_section(raw, "vault")
    assistant_data = _get_section(raw, "assistant")
    retrieval_data = _get_section(raw, "retrieval")
    storage_data = _get_section(raw, "storage")

    vault_path = os.getenv(
        "PKG_VAULT_PATH",
        vault_data.get("path", ""),
    )

    excluded = vault_data.get(
        "excluded_directories",
        VaultConfig().excluded_directories,
    )

    if not isinstance(excluded, list):
        raise ValueError(
            "vault.excluded_directories must be a list."
        )

    storage_directory = os.getenv(
        "PKG_STORAGE_DIRECTORY",
        storage_data.get("directory", "data"),
    )

    return AppConfig(
        project_root=PROJECT_ROOT,
        config_path=path,
        vault=VaultConfig(
            path=str(vault_path or "").strip(),
            watch_changes=bool(vault_data.get("watch_changes", True)),
            watch_interval_seconds=max(
                0.5, float(vault_data.get("watch_interval_seconds", 2.0))
            ),
            watch_debounce_seconds=max(
                0.5, float(vault_data.get("watch_debounce_seconds", 2.0))
            ),
            excluded_directories=[
                str(item) for item in excluded
            ],
        ),
        assistant=AssistantConfig(
            provider=os.getenv(
                "PKG_LLM_PROVIDER",
                assistant_data.get("provider", "ollama"),
            ),
            model=os.getenv(
                "PKG_LLM_MODEL",
                assistant_data.get("model", "qwen3:4b"),
            ),
            ollama_url=os.getenv(
                "PKG_OLLAMA_URL",
                assistant_data.get(
                    "ollama_url",
                    "http://localhost:11434",
                ),
            ),
            temperature=float(
                assistant_data.get("temperature", 0.2)
            ),
            request_timeout=int(
                assistant_data.get("request_timeout", 300)
            ),
        ),
        retrieval=RetrievalConfig(
            max_files=int(
                retrieval_data.get("max_files", 10)
            ),
            max_context_chars=int(
                retrieval_data.get("max_context_chars", 18000)
            ),
        ),
        storage=StorageConfig(
            directory=str(storage_directory),
        ),
    )


def save_config(
    config_data: dict[str, Any],
    config_path: str | Path | None = None,
) -> AppConfig:
    """Persist configuration updates cleanly to YAML and return reloaded AppConfig."""
    path = Path(config_path or DEFAULT_LOCAL_CONFIG_PATH).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = _load_yaml(path)
    for section in ("vault", "assistant", "retrieval", "storage"):
        if section in config_data and isinstance(config_data[section], dict):
            merged = dict(existing.get(section, {}))
            merged.update(config_data[section])
            existing[section] = merged

    tmp_path = path.with_suffix(".yaml.tmp")
    with tmp_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(existing, file, sort_keys=False, allow_unicode=True)
    tmp_path.replace(path)

    return load_config(path)
