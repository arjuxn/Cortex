
"""Vault discovery and safe file operations."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class VaultFile:
    path: Path
    relative_path: str
    title: str
    content: str
    size: int


class Vault:
    def __init__(
        self,
        root_path: str | Path,
        excluded_directories: list[str] | None = None,
    ):
        self.root = Path(root_path).expanduser().resolve()

        self.excluded_directories = {
            name.casefold()
            for name in (excluded_directories or [])
        }

        if not self.root.exists():
            raise FileNotFoundError(
                f"Vault does not exist: {self.root}"
            )

        if not self.root.is_dir():
            raise NotADirectoryError(
                f"Vault path is not a directory: {self.root}"
            )

    def _is_inside_vault(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.root)
            return True
        except ValueError:
            return False

    def _is_excluded(self, path: Path) -> bool:
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            return True

        return any(
            part.casefold() in self.excluded_directories
            for part in relative.parts
        )

    def resolve_path(
        self,
        path: str | Path = ".",
    ) -> Path:
        candidate = Path(path).expanduser()

        if not candidate.is_absolute():
            candidate = self.root / candidate

        candidate = candidate.resolve()

        if not self._is_inside_vault(candidate):
            raise ValueError("Path must remain inside the vault.")

        if self._is_excluded(candidate):
            raise ValueError("Path belongs to an excluded directory.")

        return candidate

    def iter_markdown_files(
        self,
        folder: str | Path = ".",
        recursive: bool = True,
    ) -> Iterator[Path]:
        base = self.resolve_path(folder)

        if not base.is_dir():
            return

        iterator = base.rglob("*") if recursive else base.iterdir()

        for path in iterator:
            if not path.is_file():
                continue

            if path.suffix.casefold() != ".md":
                continue

            if not self._is_inside_vault(path):
                continue

            if self._is_excluded(path):
                continue

            yield path

    def list_markdown_files(
        self,
        folder: str | Path = ".",
        recursive: bool = True,
    ) -> list[Path]:
        return sorted(
            self.iter_markdown_files(folder, recursive),
            key=lambda path: path.as_posix().casefold(),
        )

    def iter_folders(
        self,
        folder: str | Path = ".",
        recursive: bool = True,
    ) -> Iterator[Path]:
        base = self.resolve_path(folder)

        if not base.is_dir():
            return

        iterator = base.rglob("*") if recursive else base.iterdir()

        for path in iterator:
            if (
                path.is_dir()
                and self._is_inside_vault(path)
                and not self._is_excluded(path)
            ):
                yield path

    def list_folders(
        self,
        folder: str | Path = ".",
        recursive: bool = False,
    ) -> list[Path]:
        return sorted(
            self.iter_folders(folder, recursive),
            key=lambda path: path.as_posix().casefold(),
        )

    def read_note(
        self,
        path: str | Path,
    ) -> VaultFile:
        note_path = self.resolve_path(path)

        if not note_path.is_file():
            raise FileNotFoundError(note_path)

        if note_path.suffix.casefold() != ".md":
            raise ValueError("Only Markdown notes can be read.")

        content = note_path.read_text(
            encoding="utf-8-sig",
            errors="replace",
        )

        stat = note_path.stat()

        return VaultFile(
            path=note_path,
            relative_path=note_path.relative_to(
                self.root
            ).as_posix(),
            title=note_path.stem,
            content=content,
            size=stat.st_size,
        )

    def find_folders(
        self,
        name: str,
    ) -> list[Path]:
        target = name.strip().casefold()

        if not target:
            return []

        return [
            folder
            for folder in self.iter_folders(recursive=True)
            if folder.name.casefold() == target
        ]

    def find_notes(
        self,
        name: str,
    ) -> list[Path]:
        target = name.strip().casefold()

        if not target:
            return []

        return [
            path
            for path in self.iter_markdown_files()
            if path.stem.casefold() == target
        ]

    def folder_note_count(
        self,
        folder: str | Path = ".",
    ) -> int:
        return sum(
            1 for _ in self.iter_markdown_files(folder)
        )

    def get_folder_overview(self) -> list[dict]:
        overview = []

        for folder in self.list_folders(recursive=False):
            relative = folder.relative_to(self.root).as_posix()

            overview.append({
                "name": folder.name,
                "path": relative,
                "markdown_notes": self.folder_note_count(folder),
            })

        return sorted(
            overview,
            key=lambda item: (
                -item["markdown_notes"],
                item["name"].casefold(),
            ),
        )

    def get_statistics(self) -> dict:
        files = self.list_markdown_files()

        folders = self.list_folders(recursive=True)

        return {
            "vault_path": str(self.root),
            "markdown_notes": len(files),
            "folders": len(folders),
            "total_size_bytes": sum(
                path.stat().st_size for path in files
            ),
        }
