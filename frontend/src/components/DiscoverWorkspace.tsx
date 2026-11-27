import React, { useEffect, useState } from "react";
import { ExternalLink, FileText, Hash, Link2, Search, SlidersHorizontal } from "lucide-react";
import { fetchNoteDetail, fetchNotes, searchNotes } from "../api";
import type { NoteDetail, NoteSummary, RetrievalMode, SearchResultItem } from "../types";
import { FolderTree } from "./FolderTree";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { EmptyLibraryDuck } from "./EmptyLibraryDuck";

interface DiscoverWorkspaceProps {
  initialNotePath: string | null;
}

export const DiscoverWorkspace: React.FC<DiscoverWorkspaceProps> = ({
  initialNotePath,
}) => {
  const [folders, setFolders] = useState<Array<{ path: string; count: number }>>([]);
  const [tags, setTags] = useState<Array<{ name: string; count: number }>>([]);
  const [notes, setNotes] = useState<NoteSummary[]>([]);
  const [searchResults, setSearchResults] = useState<SearchResultItem[] | null>(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [showSearchOptions, setShowSearchOptions] = useState(false);
  const [selectedFolder, setSelectedFolder] = useState<string>("");
  const [selectedTag, setSelectedTag] = useState<string>("");

  const [activeNote, setActiveNote] = useState<NoteDetail | null>(null);
  const [loadingNote, setLoadingNote] = useState(false);

  const openNote = async (relativePath: string) => {
    setLoadingNote(true);
    try {
      const detail = await fetchNoteDetail(relativePath);
      setActiveNote(detail);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingNote(false);
    }
  };

  useEffect(() => {
    if (initialNotePath) {
      openNote(initialNotePath);
    }
  }, [initialNotePath]);

  useEffect(() => {
    let active = true;
    fetchNotes({
      folder: selectedFolder || undefined,
      tag: selectedTag || undefined,
    })
      .then((res) => {
        if (!active) return;
        setFolders(res.folders);
        setTags(res.tags);
        setNotes(res.notes);
      })
      .catch(console.error);
    return () => {
      active = false;
    };
  }, [selectedFolder, selectedTag]);

  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setSearchResults(null);
      return;
    }
    const timer = setTimeout(() => {
      searchNotes({
        q: trimmed,
        mode,
        folder: selectedFolder || undefined,
        tag: selectedTag || undefined,
        top_k: 20,
        strict: false,
      })
        .then((res) => setSearchResults(res.results))
        .catch(console.error);
    }, 220);
    return () => clearTimeout(timer);
  }, [query, mode, selectedFolder, selectedTag]);

  const displayedList = searchResults || notes;

  return (
    <div className="discover-layout">
      {/* Left: Folders & Tags */}
      <div className="pane" style={{ background: "rgba(10,10,12,0.55)" }}>
        <div className="inspector-header">
          <span>Vault Scope</span>
          {(selectedFolder || selectedTag) && (
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: "2px 6px", fontSize: 11 }}
              onClick={() => {
                setSelectedFolder("");
                setSelectedTag("");
              }}
            >
              Reset
            </button>
          )}
        </div>

        <div className="pane-scroll">
          <div className="mono faint" style={{ fontSize: 10.5, margin: "6px 4px" }}>
            FOLDERS
          </div>
          <button
            type="button"
            className={`list-item ${!selectedFolder ? "active" : ""}`}
            onClick={() => setSelectedFolder("")}
          >
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
              <span>All Notes</span>
              <span className="mono faint">{notes.length}</span>
            </div>
          </button>
          <FolderTree
            folders={folders}
            selectedPath={selectedFolder}
            onSelect={setSelectedFolder}
          />

          {tags.length > 0 && (
            <>
              <div
                className="mono faint"
                style={{ fontSize: 10.5, margin: "16px 4px 8px" }}
              >
                TAGS
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                {tags.slice(0, 40).map((t) => (
                  <button
                    key={t.name}
                    type="button"
                    className={`chip mono ${selectedTag === t.name ? "active" : ""}`}
                    onClick={() =>
                      setSelectedTag((prev) => (prev === t.name ? "" : t.name))
                    }
                  >
                    <Hash size={10} />
                    {t.name}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Middle: Search & Note List */}
      <div className="pane" style={{ background: "rgba(13,13,16,0.45)" }}>
        <div
          style={{
            padding: 12,
            borderBottom: "1px solid var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div style={{ position: "relative" }}>
            <Search
              size={13}
              className="faint"
              style={{ position: "absolute", left: 10, top: 10 }}
            />
            <input
              className="input"
              style={{ paddingLeft: 30 }}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search titles, ideas, and passages…"
            />
          </div>

          <button type="button" className="btn btn-ghost" style={{ alignSelf: "flex-start", padding: "4px 6px", fontSize: 11 }} onClick={() => setShowSearchOptions((value) => !value)}>
            <SlidersHorizontal size={12} /> Search options
          </button>

          {showSearchOptions && <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
            {(["hybrid", "semantic", "keyword", "graph"] as RetrievalMode[]).map((m) => (
              <button
                key={m}
                type="button"
                className={`chip ${mode === m ? "active" : ""}`}
                onClick={() => setMode(m)}
                style={{ textTransform: "capitalize" }}
              >
                {m}
              </button>
            ))}
          </div>}
        </div>

        <div className="pane-scroll">
          <div className="mono faint" style={{ fontSize: 10.5, margin: "2px 4px 9px" }}>
            {searchResults ? `${displayedList.length} MATCHING NOTES` : `${displayedList.length} NOTES`}
          </div>
          {displayedList.length === 0 ? (
            <div className="library-empty">
              <Search size={16} />
              <strong>No notes match this view</strong>
              <span>Try a broader search or clear the current filters.</span>
              {(query || selectedFolder || selectedTag) && <button type="button" className="btn" onClick={() => { setQuery(""); setSelectedFolder(""); setSelectedTag(""); }}>Clear filters</button>}
            </div>
          ) : displayedList.map((item) => {
            const isSearch = "score" in item;
            const active = activeNote?.relative_path === item.relative_path;

            return (
              <button
                key={item.relative_path}
                type="button"
                className={`list-item ${active ? "active" : ""}`}
                onClick={() => openNote(item.relative_path)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 6,
                  }}
                >
                  <span style={{ fontWeight: 500, fontSize: 13 }}>{item.title}</span>
                  {isSearch && (
                    <span className="mono faint" style={{ fontSize: 11 }}>
                      {(item as SearchResultItem).score.toFixed(2)}
                    </span>
                  )}
                </div>
                <div className="mono faint" style={{ fontSize: 10.5, marginTop: 2 }}>
                  {item.relative_path}
                </div>
                <div
                  className="muted"
                  style={{
                    fontSize: 12,
                    marginTop: 5,
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                    overflow: "hidden",
                  }}
                >
                  {isSearch && (item as SearchResultItem).matched_chunks[0]?.raw_text
                    ? (item as SearchResultItem).matched_chunks[0].raw_text
                    : item.excerpt}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right: Markdown Note Reader */}
      <div className="pane" style={{ overflowY: "auto", padding: "24px 32px" }}>
        {loadingNote ? (
          <div className="faint">Loading note...</div>
        ) : activeNote ? (
          <div style={{ maxWidth: 760, margin: "0 auto", width: "100%" }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "flex-start",
                gap: 12,
                paddingBottom: 14,
                marginBottom: 18,
                borderBottom: "1px solid var(--border-subtle)",
              }}
            >
              <div>
                <h1 style={{ margin: "0 0 6px", fontSize: 22, fontWeight: 600 }}>
                  {activeNote.title}
                </h1>
                <div className="mono faint" style={{ fontSize: 11.5 }}>
                  <FileText size={11} style={{ verticalAlign: "middle", marginRight: 5 }} />
                  {activeNote.relative_path}
                </div>
                {activeNote.tags.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 10 }}>
                    {activeNote.tags.map((t) => (
                      <span key={t} className="chip mono">
                        #{t}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {activeNote.obsidian_url && (
                <a
                  href={activeNote.obsidian_url}
                  className="btn"
                  style={{ textDecoration: "none" }}
                >
                  <ExternalLink size={13} />
                  Open in Obsidian
                </a>
              )}
            </div>

            <MarkdownRenderer content={activeNote.body} />

            {/* Graph Connections Footer */}
            {(activeNote.connections.outgoing_links.length > 0 ||
              activeNote.connections.backlinks.length > 0) && (
              <div
                className="glass-panel"
                style={{
                  marginTop: 28,
                  padding: 16,
                  borderRadius: 12,
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 16,
                }}
              >
                <div>
                  <div className="mono faint" style={{ fontSize: 11, marginBottom: 8 }}>
                    OUTGOING LINKS ({activeNote.connections.outgoing_links.length})
                  </div>
                  {activeNote.connections.outgoing_links.length === 0 ? (
                    <div className="faint" style={{ fontSize: 12 }}>None</div>
                  ) : (
                    activeNote.connections.outgoing_links.map((link) => (
                      <button
                        key={link.path}
                        type="button"
                        className="list-item"
                        onClick={() => openNote(link.path)}
                      >
                        <Link2 size={12} style={{ marginRight: 6, verticalAlign: "middle" }} />
                        {link.title}
                      </button>
                    ))
                  )}
                </div>

                <div>
                  <div className="mono faint" style={{ fontSize: 11, marginBottom: 8 }}>
                    BACKLINKS ({activeNote.connections.backlinks.length})
                  </div>
                  {activeNote.connections.backlinks.length === 0 ? (
                    <div className="faint" style={{ fontSize: 12 }}>None</div>
                  ) : (
                    activeNote.connections.backlinks.map((link) => (
                      <button
                        key={link.path}
                        type="button"
                        className="list-item"
                        onClick={() => openNote(link.path)}
                      >
                        <Link2 size={12} style={{ marginRight: 6, verticalAlign: "middle" }} />
                        {link.title}
                      </button>
                    ))
                  )}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="empty-reader">
            <EmptyLibraryDuck />
            <h2>Choose a note to read</h2>
            <p>Search your library or pick a note from the list. Nothing is opened until you choose it.</p>
          </div>
        )}
      </div>
    </div>
  );
};
