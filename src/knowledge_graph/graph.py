"""Typed knowledge graph construction from the structured note index."""

from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import unquote
from hashlib import sha256
import argparse
import json
import re

import networkx as nx

from .config import load_config


class KnowledgeGraphError(Exception):
    """Raised when graph construction or export fails."""


def stable_id(node_type: str, value: str) -> str:
    """Generate a deterministic identifier for a graph node."""
    normalized = value.strip().replace("\\", "/").casefold()
    digest = sha256(normalized.encode("utf-8")).hexdigest()[:20]
    return f"{node_type}:{digest}"


def normalize_target(target: str) -> str:
    """Normalize an Obsidian link target for matching."""
    target = unquote(target.strip())
    target = target.replace("\\", "/")
    target = target.removesuffix(".md")
    return target.strip("/").casefold()


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def add_folder(self, relative_path: str) -> str:
        folder_id = stable_id("folder", relative_path)

        self.graph.add_node(
            folder_id,
            node_type="folder",
            name=PurePosixPath(relative_path).name,
            path=relative_path,
        )

        parent = PurePosixPath(relative_path).parent

        if str(parent) not in ("", "."):
            parent_id = self.add_folder(parent.as_posix())

            self.graph.add_edge(
                parent_id,
                folder_id,
                relationship="CONTAINS_FOLDER",
            )

        return folder_id

    def add_note(self, record: dict) -> str:
        relative_path = record["relative_path"]
        note_id = stable_id("note", relative_path)

        relative = PurePosixPath(relative_path)
        parent = relative.parent

        self.graph.add_node(
            note_id,
            node_type="note",
            title=str(record.get("title", relative.stem)),
            path=relative_path,
            content_hash=str(record.get("content_hash", "")),
            word_count=int(
                record.get("metadata", {}).get("word_count", 0)
            ),
            heading_count=int(
                record.get("metadata", {}).get("heading_count", 0)
            ),
            file_size=int(record.get("file_size", 0)),
        )

        if str(parent) not in ("", "."):
            folder_id = self.add_folder(parent.as_posix())

            self.graph.add_edge(
                folder_id,
                note_id,
                relationship="CONTAINS_NOTE",
            )

        return note_id

    def add_tag(self, note_id: str, tag: str):
        normalized = tag.strip().lstrip("#")

        if not normalized:
            return

        tag_id = stable_id("tag", normalized)

        self.graph.add_node(
            tag_id,
            node_type="tag",
            name=normalized,
        )

        self.graph.add_edge(
            note_id,
            tag_id,
            relationship="HAS_TAG",
        )

    def add_attachment(
        self,
        note_id: str,
        attachment: str,
    ):
        attachment = attachment.strip()

        if not attachment:
            return

        attachment_id = stable_id("attachment", attachment)

        self.graph.add_node(
            attachment_id,
            node_type="attachment",
            name=PurePosixPath(attachment).name,
            target=attachment,
        )

        self.graph.add_edge(
            note_id,
            attachment_id,
            relationship="REFERENCES_ATTACHMENT",
        )

    def add_unresolved_reference(
        self,
        note_id: str,
        target: str,
    ):
        target = target.strip()

        if not target:
            return

        reference_id = stable_id(
            "unresolved_reference",
            target,
        )

        self.graph.add_node(
            reference_id,
            node_type="unresolved_reference",
            target=target,
        )

        self.graph.add_edge(
            note_id,
            reference_id,
            relationship="REFERENCES_UNRESOLVED",
        )

    def add_note_link(
        self,
        source_id: str,
        target_id: str,
        link_type: str = "wikilink",
        alias: str | None = None,
        heading: str | None = None,
        embedded: bool = False,
    ):
        self.graph.add_edge(
            source_id,
            target_id,
            relationship="LINKS_TO",
            link_type=link_type,
            alias=alias or "",
            heading=heading or "",
            embedded=bool(embedded),
        )

    def statistics(self) -> dict:
        node_types = Counter(
            data.get("node_type", "unknown")
            for _, data in self.graph.nodes(data=True)
        )

        relationships = Counter(
            data.get("relationship", "unknown")
            for _, _, data in self.graph.edges(data=True)
        )

        isolated_notes = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("node_type") == "note"
            and self.graph.degree(node) == 0
        ]

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": dict(node_types),
            "relationships": dict(relationships),
            "isolated_notes": len(isolated_notes),
        }

    def export_graphml(self, output_path: str | Path):
        """
        Export a GraphML-compatible representation.

        GraphML supports primitive attribute types, so structured
        attributes are serialized as JSON strings.
        """
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        export_graph = nx.MultiDiGraph()

        for node_id, attributes in self.graph.nodes(data=True):
            export_graph.add_node(
                node_id,
                **self._sanitize_attributes(attributes),
            )

        for source, target, key, attributes in self.graph.edges(
            keys=True,
            data=True,
        ):
            export_graph.add_edge(
                source,
                target,
                key=str(key),
                **self._sanitize_attributes(attributes),
            )

        temporary_path = output_path.with_name(
            output_path.stem + ".tmp.graphml"
        )

        try:
            nx.write_graphml(
                export_graph,
                temporary_path,
                encoding="utf-8",
            )
            temporary_path.replace(output_path)
        except Exception as error:
            if temporary_path.exists():
                temporary_path.unlink()

            raise KnowledgeGraphError(
                f"Could not export GraphML: {error}"
            ) from error

        return output_path

    @staticmethod
    def _sanitize_attributes(attributes: dict) -> dict:
        result = {}

        for key, value in attributes.items():
            if value is None:
                result[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                result[key] = value
            else:
                result[key] = json.dumps(
                    value,
                    ensure_ascii=False,
                )

        return result


class KnowledgeGraphBuilder:
    def __init__(self):
        self.knowledge_graph = KnowledgeGraph()

    @staticmethod
    def load_records(index_path: str | Path) -> list[dict]:
        index_path = Path(index_path).expanduser().resolve()

        if not index_path.is_file():
            raise FileNotFoundError(
                f"Structured note index not found: {index_path}"
            )

        records = []

        with index_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise KnowledgeGraphError(
                        f"Invalid JSON on index line {line_number}: {error}"
                    ) from error

                if not record.get("relative_path"):
                    raise KnowledgeGraphError(
                        f"Missing relative_path on line {line_number}"
                    )

                records.append(record)

        return records

    @staticmethod
    def build_note_lookup(
        records: list[dict],
    ) -> dict[str, set[str]]:
        """
        Build lookup keys for resolving links.

        Supports note names, paths, folder-qualified paths, and aliases.
        Ambiguous names are deliberately not resolved by guessing.
        """
        lookup = defaultdict(set)

        for record in records:
            relative_path = record["relative_path"]
            path = PurePosixPath(relative_path)

            note_id = stable_id("note", relative_path)

            lookup[normalize_target(relative_path)].add(note_id)
            lookup[normalize_target(path.with_suffix("").as_posix())].add(
                note_id
            )
            lookup[normalize_target(path.stem)].add(note_id)

            aliases = list(record.get("aliases") or [])
            frontmatter = record.get("frontmatter") or {}
            if isinstance(frontmatter, dict):
                for key in ("aliases", "alias"):
                    val = frontmatter.get(key)
                    if isinstance(val, str):
                        aliases.extend(p.strip() for p in val.split(","))
                    elif isinstance(val, list):
                        aliases.extend(str(item).strip() for item in val)

            for alias in aliases:
                normalized_alias = normalize_target(str(alias))
                if normalized_alias:
                    lookup[normalized_alias].add(note_id)

        return lookup

    @staticmethod
    def resolve_link(
        target: str,
        source_path: str,
        lookup: dict[str, set[str]],
    ) -> str | None:
        target = normalize_target(target)

        if not target:
            return None

        # External URLs are not note links.
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):
            return None

        candidates = []

        source_parent = PurePosixPath(source_path).parent

        # First try a path relative to the source note.
        if str(source_parent) not in ("", "."):
            candidates.append(
                normalize_target(
                    (source_parent / target).as_posix()
                )
            )

        candidates.append(target)

        for candidate in candidates:
            matches = lookup.get(candidate, set())

            if len(matches) == 1:
                return next(iter(matches))

            if len(matches) > 1:
                return None

        return None

    def build(
        self,
        records: list[dict],
    ) -> KnowledgeGraph:
        graph = self.knowledge_graph

        note_lookup = self.build_note_lookup(records)
        note_ids = {}

        # First pass: create all note nodes.
        for record in records:
            note_id = graph.add_note(record)
            note_ids[record["relative_path"]] = note_id

        # Second pass: create relationships.
        for record in records:
            source_id = note_ids[record["relative_path"]]

            for tag in record.get("tags", []):
                graph.add_tag(source_id, str(tag))

            for attachment in record.get("attachments", []):
                graph.add_attachment(
                    source_id,
                    str(attachment),
                )

            for link in record.get("links", []):
                target = str(link.get("target", "")).strip()

                if not target:
                    continue

                # Embedded file links and known attachments are
                # represented as attachment nodes.
                if link.get("embedded") or self._is_attachment(target):
                    graph.add_attachment(source_id, target)
                    continue

                target_id = self.resolve_link(
                    target,
                    record["relative_path"],
                    note_lookup,
                )

                if target_id:
                    graph.add_note_link(
                        source_id,
                        target_id,
                        link_type=str(
                            link.get("link_type", "wikilink")
                        ),
                        alias=link.get("alias"),
                        heading=link.get("heading"),
                        embedded=bool(link.get("embedded", False)),
                    )
                elif not re.match(
                    r"^[a-z][a-z0-9+.-]*:",
                    target.casefold(),
                ):
                    graph.add_unresolved_reference(
                        source_id,
                        target,
                    )

        return graph

    @staticmethod
    def _is_attachment(target: str) -> bool:
        suffix = PurePosixPath(target).suffix.casefold()

        return suffix in {
            ".png", ".jpg", ".jpeg", ".gif", ".svg",
            ".webp", ".bmp", ".pdf", ".mp3", ".wav",
            ".mp4", ".mov", ".webm", ".csv", ".xlsx",
            ".docx", ".pptx", ".zip", ".drawio",
        }


def get_note_connections(graph: nx.MultiDiGraph, note_path: str) -> dict:
    """Return structured graph connections (links, backlinks, tags, folder) for a note."""
    note_id = stable_id("note", note_path)

    if note_id not in graph:
        for candidate_id, data in graph.nodes(data=True):
            if data.get("node_type") == "note" and data.get("path") == note_path:
                note_id = candidate_id
                break
        else:
            return {
                "note_id": note_id,
                "outgoing_links": [],
                "backlinks": [],
                "tags": [],
                "folders": [],
                "attachments": [],
                "unresolved": [],
            }

    outgoing_links: list[dict] = []
    backlinks: list[dict] = []
    tags: list[str] = []
    folders: list[str] = []
    attachments: list[str] = []
    unresolved: list[str] = []

    seen_out: set[str] = set()
    seen_back: set[str] = set()

    for _, target_id, data in graph.out_edges(note_id, data=True):
        rel = data.get("relationship", "")
        target_data = graph.nodes.get(target_id, {})

        if rel == "LINKS_TO":
            t_path = str(target_data.get("path", ""))
            if t_path and t_path not in seen_out:
                seen_out.add(t_path)
                outgoing_links.append({
                    "id": target_id,
                    "title": target_data.get("title", t_path),
                    "path": t_path,
                    "alias": data.get("alias", ""),
                    "heading": data.get("heading", ""),
                })
        elif rel == "HAS_TAG":
            name = str(target_data.get("name", ""))
            if name and name not in tags:
                tags.append(name)
        elif rel == "REFERENCES_ATTACHMENT":
            target = str(target_data.get("target", target_data.get("name", "")))
            if target and target not in attachments:
                attachments.append(target)
        elif rel == "REFERENCES_UNRESOLVED":
            target = str(target_data.get("target", ""))
            if target and target not in unresolved:
                unresolved.append(target)

    for source_id, _, data in graph.in_edges(note_id, data=True):
        rel = data.get("relationship", "")
        source_data = graph.nodes.get(source_id, {})

        if rel == "LINKS_TO":
            s_path = str(source_data.get("path", ""))
            if s_path and s_path not in seen_back:
                seen_back.add(s_path)
                backlinks.append({
                    "id": source_id,
                    "title": source_data.get("title", s_path),
                    "path": s_path,
                    "alias": data.get("alias", ""),
                    "heading": data.get("heading", ""),
                })
        elif rel == "CONTAINS_NOTE":
            f_path = str(source_data.get("path", ""))
            if f_path and f_path not in folders:
                folders.append(f_path)

    return {
        "note_id": note_id,
        "outgoing_links": outgoing_links,
        "backlinks": backlinks,
        "tags": sorted(tags, key=str.casefold),
        "folders": folders,
        "attachments": attachments,
        "unresolved": unresolved,
    }


def build_from_index(
    index_path: str | Path,
    output_path: str | Path,
) -> dict:
    builder = KnowledgeGraphBuilder()
    records = builder.load_records(index_path)
    graph = builder.build(records)

    exported_path = graph.export_graphml(output_path)

    return {
        "input_notes": len(records),
        "output_path": str(exported_path),
        **graph.statistics(),
    }


def main():
    config = load_config()

    parser = argparse.ArgumentParser(
        description="Build a knowledge graph from an indexed vault."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=config.storage_directory / "parsed_notes.jsonl",
        help="Path to the structured JSONL note index.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=config.storage_directory / "knowledge_graph.graphml",
        help="Destination GraphML file.",
    )

    args = parser.parse_args()

    result = build_from_index(args.input, args.output)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
