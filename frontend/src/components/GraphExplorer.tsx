import React, { useCallback, useEffect, useMemo, useState } from "react";
import { AlertCircle, BookOpen, Focus, RotateCcw, Search, X } from "lucide-react";
import { fetchGraph, fetchNoteDetail } from "../api";
import type { GraphNode, GraphPayload, NoteDetail } from "../types";
import { GraphCanvas } from "./GraphCanvas";

interface GraphExplorerProps {
  onOpenNote: (relativePath: string) => void;
}

export const GraphExplorer: React.FC<GraphExplorerProps> = ({ onOpenNote }) => {
  const [graphData, setGraphData] = useState<GraphPayload | null>(null);
  const [centerPath, setCenterPath] = useState<string>("");
  const [depth, setDepth] = useState<number>(1);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [includeTags, setIncludeTags] = useState(false);
  const [includeFolders, setIncludeFolders] = useState(false);
  const [includeUnresolved, setIncludeUnresolved] = useState(false);
  const [includeUnlinked, setIncludeUnlinked] = useState(false);

  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<NoteDetail | null>(null);
  const [resetSignal, setResetSignal] = useState(0);
  const [loading, setLoading] = useState(false);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    try {
      const payload = await fetchGraph({
        center: centerPath || undefined,
        depth,
        include_tags: includeTags,
        include_folders: includeFolders,
        include_unresolved: includeUnresolved,
        connected_only: !includeUnlinked,
        q: !centerPath && searchQuery ? searchQuery : undefined,
        limit: 320,
      });
      setGraphData(payload);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, [centerPath, depth, includeTags, includeFolders, includeUnresolved, includeUnlinked, searchQuery]);

  useEffect(() => {
    const timer = setTimeout(loadGraph, 160);
    return () => clearTimeout(timer);
  }, [loadGraph]);

  const handleSelectNode = useCallback(async (node: GraphNode | null) => {
    setSelectedNode(node);
    setSelectedDetail(null);
    if (node && node.type === "note" && node.path) {
      try {
        const detail = await fetchNoteDetail(node.path);
        setSelectedDetail(detail);
      } catch {
        // ignore
      }
    }
  }, []);

  const graphInsights = useMemo(() => {
    const nodes = graphData?.nodes || [];
    const links = (graphData?.edges || []).filter((edge) => edge.relationship === "LINKS_TO");
    const nodeById = new Map(nodes.map((node) => [node.id, node]));
    const directDegree = new Map<string, number>();
    for (const edge of links) {
      directDegree.set(edge.source, (directDegree.get(edge.source) || 0) + 1);
      directDegree.set(edge.target, (directDegree.get(edge.target) || 0) + 1);
    }
    const hubs = nodes
      .filter((node) => node.type === "note" && node.path && (directDegree.get(node.id) || 0) > 0)
      .sort((left, right) => (directDegree.get(right.id) || 0) - (directDegree.get(left.id) || 0))
      .slice(0, 3)
      .map((node) => ({ node, links: directDegree.get(node.id) || 0 }));
    const missingLinkSources = selectedNode?.type === "unresolved_reference"
      ? (graphData?.edges || [])
        .filter((edge) => edge.target === selectedNode.id && edge.relationship === "REFERENCES_UNRESOLVED")
        .map((edge) => nodeById.get(edge.source))
        .filter((node): node is GraphNode => Boolean(node?.path))
      : [];

    return { hubs, missingLinkSources };
  }, [graphData, selectedNode]);

  return (
    <div className="graph-layout">
      <GraphCanvas
        nodes={graphData?.nodes || []}
        edges={graphData?.edges || []}
        selectedNodeId={selectedNode?.id || null}
        onSelectNode={handleSelectNode}
        resetSignal={resetSignal}
      />

      {/* Controls are deliberately framed around questions this view can answer. */}
      <div className="graph-controls glass-panel">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div className="graph-controls-title">
            <span>Connections</span>
            <small>Find hubs, gaps, and links that need attention.</small>
          </div>
          <button
            type="button"
            className="btn btn-ghost"
            style={{ padding: "4px 6px" }}
            onClick={() => setResetSignal((v) => v + 1)}
            title="Reset viewport"
          >
            <RotateCcw size={13} />
          </button>
        </div>

        <div style={{ position: "relative" }}>
          <Search
            size={13}
            className="faint"
            style={{ position: "absolute", left: 10, top: 10 }}
          />
          <input
            className="input"
            style={{ paddingLeft: 30 }}
            value={searchQuery}
            onChange={(e) => {
              setCenterPath("");
              setSearchQuery(e.target.value);
            }}
            placeholder="Find a note to explore…"
          />
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          <button
            type="button"
            className={`chip ${includeTags ? "active" : ""}`}
            onClick={() => setIncludeTags((v) => !v)}
          >
            Show tags
          </button>
          <button
            type="button"
            className={`chip ${includeFolders ? "active" : ""}`}
            onClick={() => setIncludeFolders((v) => !v)}
          >
            Show folders
          </button>
          <button
            type="button"
            className={`chip ${includeUnresolved ? "active" : ""}`}
            onClick={() => setIncludeUnresolved((v) => !v)}
          >
            Missing links
          </button>
          <button
            type="button"
            className={`chip ${includeUnlinked ? "active" : ""}`}
            onClick={() => setIncludeUnlinked((v) => !v)}
          >
            Unlinked notes
          </button>
        </div>

        {centerPath && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 8,
              padding: "6px 9px",
              borderRadius: 8,
              background: "rgba(255,255,255,0.06)",
              border: "1px solid var(--border-medium)",
              fontSize: 11.5,
            }}
          >
            <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
              Focus: {centerPath.split("/").pop()}
            </span>
            <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <button
                type="button"
                className={`chip ${depth === 1 ? "active" : ""}`}
                onClick={() => setDepth(1)}
              >
                1-hop
              </button>
              <button
                type="button"
                className={`chip ${depth === 2 ? "active" : ""}`}
                onClick={() => setDepth(2)}
              >
                2-hop
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                style={{ padding: 2 }}
                onClick={() => setCenterPath("")}
              >
                <X size={13} />
              </button>
            </div>
          </div>
        )}

        {graphData && (
          <div className="graph-insights">
            <div className="graph-insights-head">
              <span>{loading ? "Updating map…" : "What this map tells you"}</span>
              <small>{graphData.stats.note_links} note-to-note links</small>
            </div>
            <div className="graph-stat-grid">
              <div><strong>{graphData.stats.visible_nodes}</strong><span>in view</span></div>
              <div><strong>{graphData.stats.isolated_notes}</strong><span>unlinked</span></div>
              <div><strong>{graphData.stats.unresolved_references}</strong><span>missing refs</span></div>
            </div>
            {graphInsights.hubs.length > 0 && (
              <div className="graph-hubs">
                <span>Start with a hub</span>
                {graphInsights.hubs.map(({ node, links }) => (
                  <button key={node.id} type="button" onClick={() => setCenterPath(node.path)}>
                    {node.label} <small>{links}</small>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right Node Inspector */}
      {selectedNode && (
        <div className="graph-inspector glass-panel">
          <div className="inspector-header">
            <span className="mono faint" style={{ fontSize: 11, textTransform: "uppercase" }}>
              {selectedNode.type.replace("_", " ")}
            </span>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: 4 }}
              onClick={() => setSelectedNode(null)}
            >
              <X size={14} />
            </button>
          </div>

          <div className="inspector-body">
            <div>
              <h3 style={{ margin: "0 0 4px", fontSize: 15, fontWeight: 500 }}>
                {selectedNode.label}
              </h3>
              {selectedNode.path && (
                <div className="mono faint" style={{ fontSize: 11 }}>
                  {selectedNode.path}
                </div>
              )}
            </div>

            {selectedNode.type === "unresolved_reference" && (
              <div className="graph-explainer">
                <AlertCircle size={15} />
                <div>
                  <strong>This link needs attention</strong>
                  <p><span className="mono">{selectedNode.label}</span> is linked in a note, but no matching note exists in this indexed vault. It may have been renamed, deleted, excluded, or linked with a different path.</p>
                </div>
              </div>
            )}

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {selectedNode.type === "note" && selectedNode.path && (
                <>
                  <button
                    type="button"
                    className="btn btn-primary"
                    style={{ fontSize: 12, padding: "5px 10px" }}
                    onClick={() => onOpenNote(selectedNode.path)}
                  >
                    <BookOpen size={13} />
                    Read Note
                  </button>
                  <button
                    type="button"
                    className="btn"
                    style={{ fontSize: 12, padding: "5px 10px" }}
                    onClick={() => setCenterPath(selectedNode.path)}
                  >
                    <Focus size={13} />
                    Ego Network
                  </button>
                </>
              )}
            </div>

            {selectedNode.type === "unresolved_reference" && graphInsights.missingLinkSources.length > 0 && (
              <div>
                <div className="mono faint" style={{ fontSize: 11, marginBottom: 6 }}>LINKED FROM</div>
                {graphInsights.missingLinkSources.map((source) => (
                  <button key={source.id} type="button" className="list-item" onClick={() => setCenterPath(source.path)}>
                    <div style={{ fontSize: 12.5 }}>{source.label}</div>
                    <div className="mono faint" style={{ fontSize: 10.5 }}>{source.path}</div>
                  </button>
                ))}
              </div>
            )}

            {selectedDetail && (
              <>
                {selectedDetail.connections.outgoing_links.length > 0 && (
                  <div>
                    <div className="mono faint" style={{ fontSize: 11, marginBottom: 6 }}>
                      OUTGOING LINKS ({selectedDetail.connections.outgoing_links.length})
                    </div>
                    {selectedDetail.connections.outgoing_links.map((link) => (
                      <button
                        key={link.path}
                        type="button"
                        className="list-item"
                        onClick={() => setCenterPath(link.path)}
                      >
                        <div style={{ fontSize: 12.5 }}>{link.title}</div>
                        <div className="mono faint" style={{ fontSize: 10.5 }}>
                          {link.path}
                        </div>
                      </button>
                    ))}
                  </div>
                )}

                {selectedDetail.connections.backlinks.length > 0 && (
                  <div>
                    <div className="mono faint" style={{ fontSize: 11, marginBottom: 6 }}>
                      BACKLINKS ({selectedDetail.connections.backlinks.length})
                    </div>
                    {selectedDetail.connections.backlinks.map((link) => (
                      <button
                        key={link.path}
                        type="button"
                        className="list-item"
                        onClick={() => setCenterPath(link.path)}
                      >
                        <div style={{ fontSize: 12.5 }}>{link.title}</div>
                        <div className="mono faint" style={{ fontSize: 10.5 }}>
                          {link.path}
                        </div>
                      </button>
                    ))}
                  </div>
                )}

                {selectedDetail.tags.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                    {selectedDetail.tags.map((tag) => (
                      <span key={tag} className="chip mono">
                        #{tag}
                      </span>
                    ))}
                  </div>
                )}

                <div
                  style={{
                    fontSize: 12.5,
                    color: "var(--text-secondary)",
                    borderTop: "1px solid var(--border-subtle)",
                    paddingTop: 10,
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {selectedDetail.body.slice(0, 600)}
                  {selectedDetail.body.length > 600 ? "..." : ""}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
