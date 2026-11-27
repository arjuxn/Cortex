import React, { Suspense, useCallback, useEffect, useState } from "react";
import { BookOpen, Command, MessageSquare, Network, Settings } from "lucide-react";
import { fetchHealth, fetchNotes } from "./api";
import type { HealthStatus, ViewMode } from "./types";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { CommandPalette } from "./components/CommandPalette";
import { CortexMark } from "./components/CortexMark";

const GraphExplorer = React.lazy(() => import("./components/GraphExplorer").then((m) => ({ default: m.GraphExplorer })));
const DiscoverWorkspace = React.lazy(() => import("./components/DiscoverWorkspace").then((m) => ({ default: m.DiscoverWorkspace })));
const SettingsView = React.lazy(() => import("./components/SettingsView").then((m) => ({ default: m.SettingsView })));

export const App: React.FC = () => {
  const [view, setView] = useState<ViewMode>("chat");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [folders, setFolders] = useState<string[]>([]);
  const [openNotePath, setOpenNotePath] = useState<string | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      if (h.indexed) {
        const notesRes = await fetchNotes();
        setFolders(notesRes.folders.map((f) => f.path));
      }
    } catch (err) {
      console.error(err);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const handleOpenNote = (relativePath: string) => {
    setOpenNotePath(relativePath);
    setView("discover");
  };

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><CortexMark size={24} /></div>
          <span>Cortex</span>
        </div>

        <div className="topbar-meta">
          <button type="button" className="mobile-command" onClick={() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true }))} aria-label="Open quick search">
            <Command size={15} /> Search
          </button>
        </div>
      </header>

      {/* Workspace navigation */}
      <nav className="nav-rail" aria-label="Workspace navigation">
        <div className="nav-section-label">WORKSPACE</div>
        {[
          { id: "chat" as ViewMode, label: "Ask Cortex", icon: <MessageSquare size={17} /> },
          { id: "discover" as ViewMode, label: "Library", icon: <BookOpen size={17} /> },
          { id: "graph" as ViewMode, label: "Connections", icon: <Network size={17} /> },
        ].map((item) => (
          <button key={item.id} type="button" className={`rail-btn ${view === item.id ? "active" : ""}`} onClick={() => setView(item.id)}>
            {item.icon}<span>{item.label}</span>
          </button>
        ))}

        <button type="button" className="quick-search" onClick={() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true }))}>
          <Command size={15} /><span>Quick search</span><kbd>Ctrl K</kbd>
        </button>

        <div className="rail-spacer" />

        <button type="button" className={`rail-btn ${view === "settings" ? "active" : ""}`} onClick={() => setView("settings")}>
          <Settings size={17} /><span>Settings</span>
        </button>
      </nav>

      {/* Active Workspace */}
      <main className="workspace">
        {view === "chat" && (
          <ChatWorkspace
            health={health}
            folders={folders}
            defaultModel={health?.ollama.configured_model || "qwen3:4b"}
            onOpenNote={handleOpenNote}
            onOpenSettings={() => setView("settings")}
          />
        )}

        <Suspense fallback={<div className="empty-state">Loading workspace…</div>}>
          {view === "graph" && <GraphExplorer onOpenNote={handleOpenNote} />}

          {view === "discover" && <DiscoverWorkspace initialNotePath={openNotePath} />}

          {view === "settings" && (
            <SettingsView health={health} onRefreshHealth={refreshHealth} />
          )}
        </Suspense>
      </main>
      <CommandPalette onNavigate={setView} onOpenNote={handleOpenNote} />
    </div>
  );
};

export default App;
