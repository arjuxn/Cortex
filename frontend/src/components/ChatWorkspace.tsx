import React, { useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  ExternalLink,
  Folder,
  Loader2,
  PanelRightClose,
  PanelRightOpen,
  Send,
  SlidersHorizontal,
  Square,
  Trash2,
} from "lucide-react";
import { streamAsk } from "../api";
import type { ChatMessage, EvidencePassage, HealthStatus, SourceItem } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { FolderTree } from "./FolderTree";

interface ChatWorkspaceProps {
  health: HealthStatus | null;
  folders: string[];
  defaultModel: string;
  onOpenNote: (relativePath: string) => void;
  onOpenSettings: () => void;
}

const STARTER_PROMPTS = [
  "What are the main themes in my notes?",
  "Summarize what I know about a topic.",
  "What decisions and open questions are mentioned?",
  "How are two related notes connected?",
];

export const ChatWorkspace: React.FC<ChatWorkspaceProps> = ({
  health,
  folders,
  defaultModel,
  onOpenNote,
  onOpenSettings,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [selectedFolder, setSelectedFolder] = useState<string>("");
  const [model, setModel] = useState<string>(defaultModel);
  const [useSemantic, setUseSemantic] = useState(true);
  const [useKeyword, setUseKeyword] = useState(true);
  const [useGraph, setUseGraph] = useState(true);
  const [showInspector, setShowInspector] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showFolderPicker, setShowFolderPicker] = useState(false);

  const [activeSources, setActiveSources] = useState<SourceItem[]>([]);
  const [activeEvidence, setActiveEvidence] = useState<EvidencePassage[]>([]);
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [expandedSourceId, setExpandedSourceId] = useState<number | null>(null);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const folderScopeRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setModel(defaultModel);
  }, [defaultModel]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (!showFolderPicker) return undefined;

    const closeOnOutsideClick = (event: MouseEvent) => {
      if (!folderScopeRef.current?.contains(event.target as Node)) {
        setShowFolderPicker(false);
      }
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setShowFolderPicker(false);
    };

    document.addEventListener("mousedown", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("mousedown", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [showFolderPicker]);

  const handleCitationClick = (citationId: number, msgSources?: SourceItem[], msgEvidence?: EvidencePassage[]) => {
    if (msgSources) setActiveSources(msgSources);
    if (msgEvidence) setActiveEvidence(msgEvidence);
    setHighlightedCitation(citationId);
    setExpandedSourceId(citationId);
    setShowInspector(true);
  };

  const handleSend = async (overrideQuery?: string) => {
    const query = (overrideQuery ?? input).trim();
    if (!query || isStreaming) return;
    if (!overrideQuery) setInput("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
    };

    const assistantId = `a-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      phase: "retrieving",
      sources: [],
      evidence: [],
    };

    const history = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);
    setHighlightedCitation(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAsk(
        {
          query,
          folder: selectedFolder || null,
          top_k: 5,
          history,
          use_semantic: useSemantic,
          use_keyword: useKeyword,
          use_graph: useGraph,
          model,
        },
        {
          onStatus: (phase) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, phase } : m)),
            );
          },
          onSources: (sources, evidence) => {
            setActiveSources(sources);
            setActiveEvidence(evidence);
            if (sources.length > 0) setShowInspector(true);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, sources, evidence } : m,
              ),
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + token, phase: "generating" }
                  : m,
              ),
            );
          },
          onDone: (data) => {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== assistantId) return m;
                // `data.answer` is the final cleaned answer emitted by the server
                // after stripping <think> blocks.  It should match what was
                // streamed token-by-token.  Prefer it over the streaming buffer
                // (m.content) because the streaming buffer may still contain
                // residual whitespace from the think-stripping boundary.
                // Fall back to m.content only if the server sent an empty string.
                const finalContent = data.answer?.trim() || m.content;
                return {
                  ...m,
                  content: finalContent,
                  model: data.model,
                  elapsedSeconds: data.elapsed_seconds,
                  phase: "done",
                };
              }),
            );
          },
          onError: (errMsg) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: `Error: ${errMsg}`, phase: "error" }
                  : m,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: `Error: ${(err as Error).message}`,
                  phase: "error",
                }
              : m,
          ),
        );
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
    }
  };

  return (
    <div className={`chat-layout ${showInspector ? "" : "no-inspector"}`}>
      <div className="chat-main">
        {/* Top Context & Retrieval Bar */}
        <div className="chat-toolbar">
          <div className="toolbar-group">
            <div className="folder-scope" ref={folderScopeRef}>
              <button
                type="button"
                className="folder-scope-trigger"
                onClick={() => setShowFolderPicker((value) => !value)}
                aria-expanded={showFolderPicker}
                aria-haspopup="menu"
                aria-controls="folder-scope-menu"
              >
                <Folder size={14} />
                <span>{selectedFolder || "All notes"}</span>
                <ChevronDown size={13} />
              </button>
              {showFolderPicker && (
                <div className="folder-scope-menu" id="folder-scope-menu" role="menu">
                  <button
                    type="button"
                    className={`folder-scope-all ${!selectedFolder ? "active" : ""}`}
                    onClick={() => { setSelectedFolder(""); setShowFolderPicker(false); }}
                  >
                    All notes
                  </button>
                  <FolderTree
                    folders={folders.map((path) => ({ path }))}
                    selectedPath={selectedFolder}
                    showCounts={false}
                    onSelect={(path) => { setSelectedFolder(path); setShowFolderPicker(false); }}
                  />
                </div>
              )}
            </div>

          </div>

          <div className="toolbar-group">
            <button type="button" className={`btn btn-ghost ${showAdvanced ? "active" : ""}`} onClick={() => setShowAdvanced((value) => !value)}>
              <SlidersHorizontal size={14} /> Retrieval
            </button>
            {messages.length > 0 && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  abortRef.current?.abort();
                  setMessages([]);
                  setActiveSources([]);
                  setActiveEvidence([]);
                }}
                title="Clear conversation"
              >
                <Trash2 size={14} />
              </button>
            )}

            {isStreaming && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => abortRef.current?.abort()}
                title="Stop generating"
              >
                <Square size={14} />
                Stop
              </button>
            )}

            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => setShowInspector((v) => !v)}
              title="Toggle Evidence Inspector"
            >
              {showInspector ? <PanelRightClose size={15} /> : <PanelRightOpen size={15} />}
            </button>
          </div>
        </div>

        {showAdvanced && (
          <div className="advanced-retrieval">
            <span>Choose how Cortex finds context:</span>
            <button type="button" className={`chip ${useSemantic ? "active" : ""}`} onClick={() => setUseSemantic((v) => !v)}>Semantic</button>
            <button type="button" className={`chip ${useKeyword ? "active" : ""}`} onClick={() => setUseKeyword((v) => !v)}>Keyword</button>
            <button type="button" className={`chip ${useGraph ? "active" : ""}`} onClick={() => setUseGraph((v) => !v)}>Connections</button>
          </div>
        )}

        {/* Message Stream */}
        <div className="chat-scroll" ref={scrollRef}>
          {messages.length === 0 ? (
            <div className="empty-state glass-panel">
              <h1>{health?.indexed ? "Make sense of your notes" : "Your knowledge, ready when you are"}</h1>
              <p>
                Ask in your own words. Cortex searches your local notes, traces useful
                connections, and shows the evidence behind every answer.
              </p>

              {!health?.indexed ? (
                <div className="muted" style={{ fontSize: 12.5 }}>
                  <p className="welcome-note">Connect a folder of Markdown notes, then build an index Cortex can search.</p>
                  <div className="setup-checklist" aria-label="Workspace setup checklist">
                    <div className={health?.vault_path ? "complete" : ""}><span>1</span><p><strong>Connect a notes folder</strong><small>{health?.vault_path || "Choose your Obsidian or Markdown folder"}</small></p></div>
                    <div className={health?.ollama.reachable ? "complete" : ""}><span>2</span><p><strong>Check your assistant</strong><small>{health?.ollama.reachable ? "Assistant is ready" : "Enable an assistant in Settings"}</small></p></div>
                    <div><span>3</span><p><strong>Build your index</strong><small>Cortex will keep it updated while it runs</small></p></div>
                  </div>
                  <button type="button" className="btn btn-primary" onClick={onOpenSettings}>Set up your workspace</button>
                </div>
              ) : (
                <div>
                  <div className="workspace-glance" aria-label="Workspace overview">
                    <div><strong>{health.notes}</strong><span>notes indexed</span></div>
                    <div><strong>{health.graph_edges}</strong><span>connections found</span></div>
                    <div><strong>{health.embedding_chunks}</strong><span>searchable passages</span></div>
                  </div>
                  <div className="starter-grid">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        className="starter-card"
                        onClick={() => handleSend(prompt)}
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="chat-thread">
              {messages.map((msg) =>
                msg.role === "user" ? (
                  <div key={msg.id} className="msg-user">
                    {msg.content}
                  </div>
                ) : (
                  <div key={msg.id} className="msg-assistant">
                    <div className="msg-header">
                      <span>
                        {msg.phase === "retrieving" && "Retrieving notes & evidence..."}
                        {msg.phase === "generating" && "Synthesizing grounded answer..."}
                        {(msg.phase === "done" || msg.phase === "error") &&
                          `${msg.model || model}${msg.elapsedSeconds ? ` · ${msg.elapsedSeconds.toFixed(1)}s` : ""}`}
                      </span>
                      {msg.sources && msg.sources.length > 0 && (
                        <span>{msg.sources.length} source{msg.sources.length > 1 ? "s" : ""}</span>
                      )}
                    </div>

                    {msg.content ? (
                      <MarkdownRenderer
                        content={msg.content}
                        onCitationClick={(cid) =>
                          handleCitationClick(cid, msg.sources, msg.evidence)
                        }
                      />
                    ) : (
                      <div
                        className="muted"
                        style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}
                      >
                        <Loader2 size={14} className="spin" />
                        <span>
                          {msg.phase === "retrieving"
                            ? "Searching vault index..."
                            : "Thinking..."}
                        </span>
                      </div>
                    )}

                    {msg.sources && msg.sources.length > 0 && (
                      <div className="source-strip">
                        {msg.sources.map((src) => (
                          <button
                            key={src.citation_id}
                            type="button"
                            className={`source-tag ${
                              highlightedCitation === src.citation_id ? "active" : ""
                            }`}
                            onClick={() =>
                              handleCitationClick(
                                src.citation_id,
                                msg.sources,
                                msg.evidence,
                              )
                            }
                          >
                            <span className="mono">[{src.citation_id}]</span>
                            <span>{src.title}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ),
              )}
            </div>
          )}
        </div>

        {/* Composer */}
        <div className="composer-wrap">
          <form
            className="composer glass-elevated"
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
          >
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder="Ask a question about your notes..."
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={isStreaming || !input.trim()}
              style={{ borderRadius: 10, padding: "8px 12px" }}
            >
              {isStreaming ? <Loader2 size={15} /> : <Send size={15} />}
            </button>
          </form>
        </div>
      </div>

      {/* Right Source & Evidence Inspector */}
      {showInspector && (
        <aside className="inspector">
          <div className="inspector-header">
            <span>Sources & Evidence</span>
            <span className="mono faint" style={{ fontSize: 11 }}>
              {activeSources.length} retrieved
            </span>
          </div>

          <div className="inspector-body">
            {activeSources.length === 0 ? (
              <div className="faint" style={{ fontSize: 12.5, padding: "12px 2px" }}>
                Ask a question or click any citation pill <span className="mono">[1]</span> to
                inspect the exact retrieved notes, score breakdown, and evidence passages.
              </div>
            ) : (
              activeSources.map((src) => {
                const passages = activeEvidence.filter(
                  (e) => e.citation_id === src.citation_id,
                );
                const isExpanded =
                  expandedSourceId === src.citation_id ||
                  highlightedCitation === src.citation_id;

                return (
                  <div
                    key={src.citation_id}
                    className={`source-card ${
                      highlightedCitation === src.citation_id ? "highlighted" : ""
                    }`}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "flex-start",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 500, fontSize: 13 }}>
                          <span className="mono faint">[{src.citation_id}] </span>
                          {src.title}
                        </div>
                        <div
                          className="mono faint"
                          style={{
                            fontSize: 11,
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {src.relative_path}
                        </div>
                      </div>
                      <span className="mono" style={{ fontSize: 11.5 }}>
                        {src.score.toFixed(2)}
                      </span>
                    </div>

                    {/* Signal Breakdown */}
                    <div className="score-bars">
                      <div className="score-bar-item">
                        <div>SEM {Math.round(src.semantic_score * 100)}%</div>
                        <div className="score-track">
                          <div
                            className="score-fill"
                            style={{ width: `${Math.min(100, src.semantic_score * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="score-bar-item">
                        <div>BM25 {Math.round(src.keyword_score * 100)}%</div>
                        <div className="score-track">
                          <div
                            className="score-fill"
                            style={{ width: `${Math.min(100, src.keyword_score * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="score-bar-item">
                        <div>GRAPH {Math.round(src.graph_score * 100)}%</div>
                        <div className="score-track">
                          <div
                            className="score-fill"
                            style={{ width: `${Math.min(100, src.graph_score * 100)}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    {src.graph_reasons.length > 0 && (
                      <div className="faint" style={{ fontSize: 11, marginBottom: 8 }}>
                        {src.graph_reasons.join(" · ")}
                      </div>
                    )}

                    {passages.length > 0 && (
                      <div
                        style={{
                          padding: "8px 10px",
                          borderRadius: 8,
                          background: "rgba(0,0,0,0.35)",
                          border: "1px solid var(--border-subtle)",
                          fontSize: 12,
                          color: "var(--text-secondary)",
                          marginBottom: 8,
                          maxHeight: isExpanded ? 260 : 96,
                          overflowY: "auto",
                          whiteSpace: "pre-wrap",
                        }}
                      >
                        {passages[0].text}
                      </div>
                    )}

                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: "4px 9px", fontSize: 11.5 }}
                        onClick={() => onOpenNote(src.relative_path)}
                      >
                        <BookOpen size={12} />
                        Open Note
                      </button>

                      {src.obsidian_url && (
                        <a
                          href={src.obsidian_url}
                          className="btn"
                          style={{
                            padding: "4px 9px",
                            fontSize: 11.5,
                            textDecoration: "none",
                          }}
                        >
                          <ExternalLink size={12} />
                          Obsidian
                        </a>
                      )}

                      <button
                        type="button"
                        className="btn btn-ghost"
                        style={{ padding: "4px 8px", fontSize: 11.5, marginLeft: "auto" }}
                        onClick={() =>
                          setExpandedSourceId(isExpanded ? null : src.citation_id)
                        }
                      >
                        {isExpanded ? "Collapse" : "Expand"}
                        <ArrowUpRight size={12} />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>
      )}
    </div>
  );
};
