import React, { useEffect, useState } from "react";
import { CheckCircle2, Database, Loader2, RefreshCw, Save, Trash2 } from "lucide-react";
import { clearLocalIndex, fetchConfig, fetchIndexJob, startIndexing, updateConfig } from "../api";
import type { AppConfigPayload, HealthStatus, IndexJob, IndexResult } from "../types";

interface SettingsViewProps {
  health: HealthStatus | null;
  onRefreshHealth: () => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  health,
  onRefreshHealth,
}) => {
  const [config, setConfig] = useState<AppConfigPayload | null>(null);
  const [vaultPath, setVaultPath] = useState("");
  const [excludedDirs, setExcludedDirs] = useState("");
  const [model, setModel] = useState("qwen3:4b");
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434");
  const [temperature, setTemperature] = useState(0.1);
  const [maxFiles, setMaxFiles] = useState(5);
  const [watchChanges, setWatchChanges] = useState(true);

  const [saving, setSaving] = useState(false);
  const [indexing, setIndexing] = useState(false);
  const [forceEmbeddings, setForceEmbeddings] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [indexResult, setIndexResult] = useState<IndexResult | null>(null);
  const [indexJob, setIndexJob] = useState<IndexJob | null>(null);

  useEffect(() => {
    fetchConfig()
      .then((cfg) => {
        setConfig(cfg);
        setVaultPath(cfg.vault.path || "");
        setExcludedDirs((cfg.vault.excluded_directories || []).join(", "));
        setModel(cfg.assistant.model || "qwen3:4b");
        setOllamaUrl(cfg.assistant.ollama_url || "http://localhost:11434");
        setTemperature(cfg.assistant.temperature ?? 0.1);
        setMaxFiles(cfg.retrieval.max_files ?? 5);
        setWatchChanges(cfg.vault.watch_changes ?? true);
      })
      .catch((err) => setErrorMessage(err.message));
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const updated = await updateConfig({
        vault_path: vaultPath,
        watch_changes: watchChanges,
        excluded_directories: excludedDirs
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        model,
        ollama_url: ollamaUrl,
        temperature: Number(temperature),
        max_files: Number(maxFiles),
      });
      setConfig(updated);
      await onRefreshHealth();
      setStatusMessage("Configuration saved to settings.local.yaml.");
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const handleRunIndex = async () => {
    setIndexing(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const { job } = await startIndexing({
        vault_path: vaultPath || undefined,
        force_rebuild_embeddings: forceEmbeddings,
      });
      setIndexJob(job);
      let current = job;
      while (current.status === "queued" || current.status === "running") {
        await new Promise((resolve) => window.setTimeout(resolve, 700));
        current = await fetchIndexJob(job.id);
        setIndexJob(current);
      }
      if (current.status === "failed") throw new Error(current.error || "Indexing failed.");
      if (current.result) setIndexResult(current.result);
      await onRefreshHealth();
      setStatusMessage("Vault indexing completed.");
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setIndexing(false);
    }
  };

  const handleClearIndex = async () => {
    if (!window.confirm("Delete all generated local index files? Your Obsidian notes will not be changed.")) {
      return;
    }
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await clearLocalIndex();
      setIndexResult(null);
      await onRefreshHealth();
      setStatusMessage("Generated local index files deleted. Your vault was not changed.");
    } catch (err) {
      setErrorMessage((err as Error).message);
    }
  };

  return (
    <div style={{ width: "100%", height: "100%", overflowY: "auto", padding: "28px 32px" }}>
      <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", flexDirection: "column", gap: 20 }}>
        <div>
          <h1 style={{ margin: "0 0 6px", fontSize: 22, fontWeight: 600 }}>
            Vault & Engine Settings
          </h1>
          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            Connect any local Obsidian vault, configure local Ollama inference, and manage
            incremental indexing.
          </p>
        </div>

        {/* System Metrics */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
            gap: 10,
          }}
        >
          {[
            { label: "Indexed Notes", value: health?.notes ?? 0 },
            { label: "Graph Nodes", value: health?.graph_nodes ?? 0 },
            { label: "Graph Edges", value: health?.graph_edges ?? 0 },
            { label: "Vector Chunks", value: health?.embedding_chunks ?? 0 },
          ].map((stat) => (
            <div
              key={stat.label}
              className="glass-panel"
              style={{ padding: "14px 16px", borderRadius: 12 }}
            >
              <div className="faint" style={{ fontSize: 11.5 }}>{stat.label}</div>
              <div className="mono" style={{ fontSize: 22, fontWeight: 600, marginTop: 4 }}>
                {stat.value}
              </div>
            </div>
          ))}
        </div>

        {/* Indexing Card */}
        <div className="glass-panel" style={{ padding: 20, borderRadius: 14 }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <div>
              <div style={{ fontWeight: 500, fontSize: 14.5, display: "flex", alignItems: "center", gap: 8 }}>
                <Database size={15} />
                Incremental Vault Indexing
              </div>
              <div className="muted" style={{ fontSize: 12.5, marginTop: 4 }}>
                Parses changed Markdown files by content hash, rebuilds the typed graph,
                and updates only modified chunk embeddings.
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }} className="muted">
                <input
                  type="checkbox"
                  checked={forceEmbeddings}
                  onChange={(e) => setForceEmbeddings(e.target.checked)}
                />
                Force full re-embed
              </label>
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleRunIndex}
                disabled={indexing}
              >
                {indexing ? <Loader2 size={14} /> : <RefreshCw size={14} />}
                {indexing ? (indexJob?.status === "queued" ? "Queued..." : "Indexing...") : "Run Indexing"}
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={handleClearIndex}
                disabled={indexing || !health?.indexed}
                title="Delete generated index files only"
              >
                <Trash2 size={14} />
                Clear Local Index
              </button>
            </div>
          </div>

          {indexResult && (
            <div
              style={{
                marginTop: 16,
                padding: 12,
                borderRadius: 10,
                background: "rgba(0,0,0,0.35)",
                border: "1px solid var(--border-subtle)",
                display: "grid",
                gridTemplateColumns: "repeat(3, 1fr)",
                gap: 12,
                fontSize: 12,
              }}
            >
              <div>
                <div className="faint mono">INGESTION</div>
                <div style={{ marginTop: 4 }}>
                  Total: {indexResult.ingestion.total_notes} · Added: {indexResult.ingestion.added} · Changed: {indexResult.ingestion.changed}
                </div>
              </div>
              <div>
                <div className="faint mono">KNOWLEDGE GRAPH</div>
                <div style={{ marginTop: 4 }}>
                  {indexResult.graph.nodes} nodes · {indexResult.graph.edges} edges
                </div>
              </div>
              <div>
                <div className="faint mono">EMBEDDINGS</div>
                <div style={{ marginTop: 4 }}>
                  {indexResult.embeddings.status} ({indexResult.embeddings.chunks ?? 0} chunks)
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Configuration Form */}
        <form
          className="glass-panel"
          style={{ padding: 20, borderRadius: 14, display: "flex", flexDirection: "column", gap: 14 }}
          onSubmit={handleSave}
        >
          <div style={{ fontWeight: 500, fontSize: 14.5 }}>Configuration</div>

          <div>
            <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
              Obsidian Vault Path
            </label>
            <input
              className="input mono"
              value={vaultPath}
              onChange={(e) => setVaultPath(e.target.value)}
              placeholder="C:\Users\...\Documents\Obsidian-vault"
            />
          </div>

          <label className="muted" style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
            <input
              type="checkbox"
              checked={watchChanges}
              onChange={(e) => setWatchChanges(e.target.checked)}
            />
            Automatically index added, changed, or removed Markdown notes while the app is running
          </label>

          <div>
            <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
              Excluded Directories (comma-separated)
            </label>
            <input
              className="input mono"
              value={excludedDirs}
              onChange={(e) => setExcludedDirs(e.target.value)}
            />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div>
              <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
                Ollama Model
              </label>
              <input
                className="input mono"
                value={model}
                onChange={(e) => setModel(e.target.value)}
              />
            </div>

            <div>
              <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
                Ollama Server URL
              </label>
              <input
                className="input mono"
                value={ollamaUrl}
                onChange={(e) => setOllamaUrl(e.target.value)}
              />
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div>
              <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
                Temperature ({temperature})
              </label>
              <input
                className="input mono"
                type="number"
                step="0.05"
                min="0"
                max="1.5"
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
              />
            </div>

            <div>
              <label className="muted" style={{ display: "block", fontSize: 12, marginBottom: 6 }}>
                Max Retrieved Sources
              </label>
              <input
                className="input mono"
                type="number"
                min="1"
                max="20"
                value={maxFiles}
                onChange={(e) => setMaxFiles(Number(e.target.value))}
              />
            </div>
          </div>

          {config && (
            <div className="mono faint" style={{ fontSize: 11 }}>
              Storage directory: {config.storage.directory}
            </div>
          )}

          {statusMessage && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                fontSize: 12.5,
                padding: "8px 12px",
                borderRadius: 8,
                background: "rgba(255,255,255,0.06)",
                border: "1px solid var(--border-medium)",
              }}
            >
              <CheckCircle2 size={14} />
              {statusMessage}
            </div>
          )}

          {errorMessage && (
            <div
              style={{
                fontSize: 12.5,
                padding: "8px 12px",
                borderRadius: 8,
                background: "rgba(255,255,255,0.04)",
                border: "1px solid var(--border-strong)",
                color: "var(--text-primary)",
              }}
            >
              {errorMessage}
            </div>
          )}

          <div style={{ display: "flex", justifyContent: "flex-end" }}>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              <Save size={14} />
              {saving ? "Saving..." : "Save Configuration"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
