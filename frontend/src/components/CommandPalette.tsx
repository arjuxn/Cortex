import React, { useEffect, useRef, useState } from "react";
import { BookOpen, Command, MessageSquare, Network, Search, Settings, X } from "lucide-react";
import { searchNotes } from "../api";
import type { ViewMode } from "../types";

interface CommandPaletteProps {
  onNavigate: (view: ViewMode) => void;
  onOpenNote: (path: string) => void;
}

const actions: Array<{ view: ViewMode; label: string; hint: string; icon: React.ReactNode }> = [
  { view: "chat", label: "Ask Cortex", hint: "Ask a question across your notes", icon: <MessageSquare size={16} /> },
  { view: "discover", label: "Browse library", hint: "Search, read, and filter notes", icon: <BookOpen size={16} /> },
  { view: "graph", label: "Explore connections", hint: "See linked notes and concepts", icon: <Network size={16} /> },
  { view: "settings", label: "Open workspace settings", hint: "Vault, index, and model controls", icon: <Settings size={16} /> },
];

export const CommandPalette: React.FC<CommandPaletteProps> = ({ onNavigate, onOpenNote }) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [notes, setNotes] = useState<Array<{ title: string; relative_path: string }>>([]);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOpen((value) => !value);
      }
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (open) window.setTimeout(() => inputRef.current?.focus(), 0);
  }, [open]);

  useEffect(() => {
    const term = query.trim();
    if (!term) { setNotes([]); return; }
    const timer = window.setTimeout(() => {
      searchNotes({ q: term, top_k: 6, strict: false })
        .then((result) => setNotes(result.results))
        .catch(() => setNotes([]));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [query]);

  const close = () => { setOpen(false); setQuery(""); };
  if (!open) return null;

  return (
    <div className="command-backdrop" role="presentation" onMouseDown={close}>
      <section className="command-palette glass-elevated" role="dialog" aria-modal="true" aria-label="Quick search" onMouseDown={(event) => event.stopPropagation()}>
        <div className="command-input-wrap">
          <Search size={18} />
          <input ref={inputRef} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search notes or jump to a workspace…" aria-label="Search notes or commands" />
          <button type="button" className="icon-button" onClick={close} aria-label="Close quick search"><X size={17} /></button>
        </div>
        <div className="command-results">
          <div className="command-label">{query.trim() ? "NOTES" : "WORKSPACES"}</div>
          {query.trim() ? notes.length ? notes.map((note) => (
            <button key={note.relative_path} type="button" className="command-row" onClick={() => { onOpenNote(note.relative_path); close(); }}>
              <BookOpen size={16} /><span><strong>{note.title}</strong><small>{note.relative_path}</small></span>
            </button>
          )) : <p className="command-empty">No matching notes yet.</p> : actions.map((action) => (
            <button key={action.view} type="button" className="command-row" onClick={() => { onNavigate(action.view); close(); }}>
              {action.icon}<span><strong>{action.label}</strong><small>{action.hint}</small></span>
            </button>
          ))}
        </div>
        <footer><Command size={13} /><span>Ctrl K</span><span>to search</span><span className="command-escape">Esc to close</span></footer>
      </section>
    </div>
  );
};
