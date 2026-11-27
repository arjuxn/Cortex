"""Obsidian vault ingestion and structured indexing."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import os

from .parser import MarkdownParser
from .vault import Vault


class IngestionError(Exception):
    """Raised when vault ingestion fails."""


class IngestionPipeline:
    def __init__(
        self,
        vault: Vault,
        parser: MarkdownParser | None = None,
        output_directory: str | Path = "data",
    ):
        self.vault = vault
        self.parser = parser or MarkdownParser()

        self.output_directory = Path(
            output_directory
        ).expanduser().resolve()

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.index_path = (
            self.output_directory / "parsed_notes.jsonl"
        )

        self.metadata_path = (
            self.output_directory / "ingestion_metadata.json"
        )

    @staticmethod
    def _hash_content(content: str) -> str:
        return sha256(
            content.encode("utf-8")
        ).hexdigest()

    def _load_previous_index(self) -> dict[str, dict]:
        previous = {}

        if not self.index_path.exists():
            return previous

        try:
            with self.index_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                for line in file:
                    if not line.strip():
                        continue

                    record = json.loads(line)

                    relative_path = record.get("relative_path")

                    if relative_path:
                        previous[relative_path] = record

        except (OSError, json.JSONDecodeError) as error:
            raise IngestionError(
                f"Could not read previous index: {error}"
            ) from error

        return previous

    def _serialize_note(
        self,
        note_path: Path,
    ) -> dict[str, Any]:
        vault_file = self.vault.read_note(note_path)

        parsed = self.parser.parse(
            vault_file.content,
            title=vault_file.title,
        )

        content_hash = self._hash_content(
            vault_file.content
        )

        return {
            "id": content_hash[:16],
            "title": parsed.title,
            "relative_path": vault_file.relative_path,
            "content": parsed.content,
            "body": parsed.body,
            "frontmatter": parsed.frontmatter,
            "aliases": parsed.aliases,
            "tags": parsed.tags,
            "links": [
                asdict(link)
                for link in parsed.links
            ],
            "attachments": parsed.attachments,
            "headings": parsed.headings,
            "metadata": parsed.metadata,
            "content_hash": content_hash,
            "file_size": vault_file.size,
            "modified_at": datetime.fromtimestamp(
                note_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat(),
            "indexed_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

    def _write_jsonl(
        self,
        records: list[dict],
    ) -> None:
        temporary_path = self.index_path.with_suffix(
            self.index_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                for record in records:
                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                file.flush()
                os.fsync(file.fileno())

            temporary_path.replace(self.index_path)

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()

            raise

    def _write_metadata(
        self,
        metadata: dict,
    ) -> None:
        temporary_path = self.metadata_path.with_suffix(
            self.metadata_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    metadata,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

                file.flush()
                os.fsync(file.fileno())

            temporary_path.replace(self.metadata_path)

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()

            raise

    def run(self) -> dict:
        """
        Scan the vault and build the structured note index.

        Existing CSV and graph files are not modified.
        """

        previous_records = self._load_previous_index()

        note_paths = self.vault.list_markdown_files()

        records = []

        added = 0
        changed = 0
        unchanged = 0
        failed = 0

        errors = []
        current_paths = set()

        for note_path in note_paths:
            relative_path = note_path.relative_to(
                self.vault.root
            ).as_posix()

            current_paths.add(relative_path)

            try:
                record = self._serialize_note(note_path)

                previous = previous_records.get(relative_path)

                if previous is None:
                    added += 1

                elif previous.get("content_hash") != record["content_hash"]:
                    changed += 1

                else:
                    unchanged += 1

                records.append(record)

            except Exception as error:
                failed += 1

                errors.append({
                    "path": relative_path,
                    "error": str(error),
                })

        removed = len(
            set(previous_records) - current_paths
        )

        records.sort(
            key=lambda item: item["relative_path"].casefold()
        )

        # Do not replace a previous complete index with a
        # potentially incomplete index if parsing failed.
        if failed and self.index_path.exists():
            raise IngestionError(
                f"{failed} notes failed to parse. "
                "The previous index has been preserved. "
                f"First error: {errors[0]}"
            )

        self._write_jsonl(records)

        metadata = {
            "schema_version": 1,
            "vault_path": str(self.vault.root),
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_notes": len(records),
            "added": added,
            "changed": changed,
            "unchanged": unchanged,
            "removed": removed,
            "failed": failed,
            "index_file": self.index_path.name,
            "errors": errors,
        }

        self._write_metadata(metadata)

        return metadata


def ingest_vault(
    vault_path: str | Path,
    output_directory: str | Path = "data",
    excluded_directories: list[str] | None = None,
) -> dict:
    """Convenience function for ingesting an Obsidian vault."""

    vault = Vault(
        root_path=vault_path,
        excluded_directories=excluded_directories,
    )

    pipeline = IngestionPipeline(
        vault=vault,
        output_directory=output_directory,
    )

    return pipeline.run()
