"""Markdown and Obsidian syntax parser."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any
import re

import yaml


@dataclass
class ParsedLink:
    target: str
    alias: str | None = None
    heading: str | None = None
    block_id: str | None = None
    embedded: bool = False
    link_type: str = "wikilink"


@dataclass
class ParsedNote:
    title: str
    content: str
    body: str
    frontmatter: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    links: list[ParsedLink] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)


class MarkdownParser:
    FRONTMATTER_PATTERN = re.compile(
        r"\A(?:\ufeff)?---[ \t]*\r?\n(.*?)"
        r"\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)",
        re.DOTALL,
    )

    WIKILINK_PATTERN = re.compile(
        r"(?P<embed>!)?\[\[(?P<target>[^\[\]]+)\]\]"
    )

    MARKDOWN_LINK_PATTERN = re.compile(
        r"(?P<embed>!)?\[(?P<text>[^\]]*)\]"
        r"\((?P<target>[^)\s]+)(?:\s+[^)]*)?\)"
    )

    # Obsidian tags require at least a leading letter or underscore so numeric
    # references like #1, #2, #123 in tables or lists are not parsed as tags.
    INLINE_TAG_PATTERN = re.compile(
        r"(?<![\w/])#([A-Za-z_][A-Za-z0-9_/-]*)"
    )

    HEADING_PATTERN = re.compile(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$",
        re.MULTILINE,
    )

    def parse(
        self,
        markdown: str,
        title: str | None = None,
    ) -> ParsedNote:
        markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")

        frontmatter, body = self._extract_frontmatter(markdown)

        # A semantic title in the note should win over its filename.  The
        # filename remains a stable fallback for notes without either field.
        note_title = self._extract_title(body, frontmatter)
        if note_title == "Untitled" and title and str(title).strip():
            note_title = str(title).strip()

        aliases = self._extract_aliases(frontmatter)
        tags = self._extract_tags(body, frontmatter)
        links = self._extract_links(body)

        attachments = sorted({
            link.target
            for link in links
            if link.embedded or self._looks_like_attachment(link.target)
        })

        headings = self.HEADING_PATTERN.findall(body)

        return ParsedNote(
            title=note_title,
            content=markdown,
            body=body,
            frontmatter=frontmatter,
            tags=tags,
            links=links,
            attachments=attachments,
            headings=headings,
            metadata={
                "word_count": len(body.split()),
                "character_count": len(body),
                "heading_count": len(headings),
                "link_count": len(links),
                "tag_count": len(tags),
                "attachment_count": len(attachments),
                "alias_count": len(aliases),
            },
            aliases=aliases,
        )

    def _extract_frontmatter(
        self,
        markdown: str,
    ) -> tuple[dict[str, Any], str]:
        match = self.FRONTMATTER_PATTERN.match(markdown)

        if not match:
            return {}, markdown

        raw = match.group(1)

        try:
            data = yaml.safe_load(raw) or {}

            if not isinstance(data, dict):
                data = {}

        except yaml.YAMLError:
            data = {}

        body = markdown[match.end():]

        return data, body

    def _extract_title(
        self,
        body: str,
        frontmatter: dict[str, Any],
    ) -> str:
        frontmatter_title = frontmatter.get("title")

        if frontmatter_title:
            return str(frontmatter_title).strip()

        heading_match = self.HEADING_PATTERN.search(body)

        if heading_match:
            return heading_match.group(1).strip()

        return "Untitled"

    @staticmethod
    def _extract_aliases(frontmatter: dict[str, Any]) -> list[str]:
        aliases: list[str] = []
        seen: set[str] = set()

        for key in ("aliases", "alias"):
            value = frontmatter.get(key)
            if isinstance(value, str):
                candidates = [part.strip() for part in value.split(",")]
            elif isinstance(value, list):
                candidates = [str(item).strip() for item in value]
            else:
                candidates = []

            for candidate in candidates:
                if candidate and candidate.casefold() not in seen:
                    seen.add(candidate.casefold())
                    aliases.append(candidate)

        return aliases

    def _extract_tags(
        self,
        body: str,
        frontmatter: dict[str, Any],
    ) -> list[str]:
        tags = set()

        frontmatter_tags = frontmatter.get("tags", [])

        if isinstance(frontmatter_tags, str):
            frontmatter_tags = [
                part.strip()
                for part in re.split(r"[\s,]+", frontmatter_tags)
                if part.strip()
            ]

        if isinstance(frontmatter_tags, list):
            for tag in frontmatter_tags:
                if isinstance(tag, str):
                    clean = tag.strip().lstrip("#")
                    if clean and re.match(r"^[A-Za-z_][A-Za-z0-9_/-]*$", clean):
                        tags.add(clean)

        cleaned_body = self._remove_code_blocks(body)
        cleaned_body = self._remove_inline_code(cleaned_body)
        cleaned_body = self._remove_links(cleaned_body)

        for match in self.INLINE_TAG_PATTERN.findall(cleaned_body):
            tags.add(match)

        return sorted(tags, key=str.casefold)

    def _extract_links(
        self,
        body: str,
    ) -> list[ParsedLink]:
        text = self._remove_code_blocks(body)

        links = []

        for match in self.WIKILINK_PATTERN.finditer(text):
            target, alias, heading, block_id = self._parse_wikilink_target(
                match.group("target")
            )

            if not target:
                continue

            links.append(
                ParsedLink(
                    target=target,
                    alias=alias,
                    heading=heading,
                    block_id=block_id,
                    embedded=bool(match.group("embed")),
                    link_type="wikilink",
                )
            )

        text_without_wikilinks = self.WIKILINK_PATTERN.sub("", text)

        for match in self.MARKDOWN_LINK_PATTERN.finditer(
            text_without_wikilinks
        ):
            target = match.group("target").strip()

            if not target:
                continue

            links.append(
                ParsedLink(
                    target=target,
                    alias=match.group("text").strip() or None,
                    embedded=bool(match.group("embed")),
                    link_type="markdown",
                )
            )

        return self._deduplicate_links(links)

    def _parse_wikilink_target(
        self,
        raw_target: str,
    ) -> tuple[str, str | None, str | None, str | None]:
        target = raw_target.strip()

        alias = None
        heading = None
        block_id = None

        if "|" in target:
            target, alias = target.split("|", 1)
            alias = alias.strip() or None

        if "#" in target:
            target, heading = target.split("#", 1)
            heading = heading.strip() or None

        if "^" in target:
            target, block_id = target.split("^", 1)
            block_id = block_id.strip() or None

        return (
            target.strip(),
            alias,
            heading,
            block_id,
        )

    def _deduplicate_links(
        self,
        links: list[ParsedLink],
    ) -> list[ParsedLink]:
        result = []
        seen = set()

        for link in links:
            key = (
                link.target,
                link.alias,
                link.heading,
                link.block_id,
                link.embedded,
                link.link_type,
            )

            if key not in seen:
                seen.add(key)
                result.append(link)

        return result

    def _looks_like_attachment(self, target: str) -> bool:
        suffix = PurePosixPath(target).suffix.casefold()

        return suffix in {
            ".png", ".jpg", ".jpeg", ".gif", ".svg",
            ".webp", ".bmp", ".pdf", ".mp3", ".wav",
            ".mp4", ".mov", ".webm", ".csv", ".xlsx",
            ".docx", ".pptx", ".zip", ".drawio",
        }

    def _remove_code_blocks(self, text: str) -> str:
        return re.sub(
            r"(```|~~~).*?\1",
            "",
            text,
            flags=re.DOTALL,
        )

    def _remove_inline_code(self, text: str) -> str:
        return re.sub(r"`[^`]*`", "", text)

    def _remove_links(self, text: str) -> str:
        text = self.WIKILINK_PATTERN.sub("", text)
        return self.MARKDOWN_LINK_PATTERN.sub("", text)
