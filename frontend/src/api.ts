import type {
  AppConfigPayload,
  EvidencePassage,
  GraphPayload,
  HealthStatus,
  IndexJob,
  IndexResult,
  NoteDetail,
  NoteSummary,
  RetrievalMode,
  SearchResultItem,
  SourceItem,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/api/health");
}

export function fetchConfig(): Promise<AppConfigPayload> {
  return requestJson<AppConfigPayload>("/api/config");
}

export function updateConfig(payload: {
  vault_path?: string;
  watch_changes?: boolean;
  excluded_directories?: string[];
  model?: string;
  ollama_url?: string;
  temperature?: number;
  max_files?: number;
  max_context_chars?: number;
}): Promise<AppConfigPayload> {
  return requestJson<AppConfigPayload>("/api/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function runIndexing(payload?: {
  vault_path?: string;
  force_rebuild_embeddings?: boolean;
}): Promise<IndexResult> {
  return requestJson<IndexResult>("/api/index/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

export function startIndexing(payload?: {
  vault_path?: string;
  force_rebuild_embeddings?: boolean;
}): Promise<{ job: IndexJob }> {
  return requestJson<{ job: IndexJob }>("/api/index/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...(payload || {}), background: true }),
  });
}

export function fetchIndexJob(jobId: string): Promise<IndexJob> {
  return requestJson<IndexJob>(`/api/index/jobs/${encodeURIComponent(jobId)}`);
}

export function clearLocalIndex(): Promise<{ removed: string[] }> {
  return requestJson<{ removed: string[] }>("/api/index", { method: "DELETE" });
}

export function fetchNotes(params?: {
  folder?: string;
  tag?: string;
  q?: string;
}): Promise<{
  total: number;
  folders: Array<{ path: string; count: number }>;
  tags: Array<{ name: string; count: number }>;
  notes: NoteSummary[];
}> {
  const sp = new URLSearchParams();
  if (params?.folder) sp.set("folder", params.folder);
  if (params?.tag) sp.set("tag", params.tag);
  if (params?.q) sp.set("q", params.q);
  const qs = sp.toString();
  return requestJson(`/api/notes${qs ? `?${qs}` : ""}`);
}

export function fetchNoteDetail(relativePath: string): Promise<NoteDetail> {
  const encoded = relativePath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return requestJson<NoteDetail>(`/api/notes/${encoded}`);
}

export function searchNotes(params: {
  q: string;
  mode?: RetrievalMode;
  folder?: string;
  tag?: string;
  top_k?: number;
  strict?: boolean;
}): Promise<{ query: string; mode: string; count: number; results: SearchResultItem[] }> {
  const sp = new URLSearchParams({ q: params.q });
  if (params.mode) sp.set("mode", params.mode);
  if (params.folder) sp.set("folder", params.folder);
  if (params.tag) sp.set("tag", params.tag);
  if (params.top_k) sp.set("top_k", String(params.top_k));
  if (params.strict !== undefined) sp.set("strict", String(params.strict));
  return requestJson(`/api/search?${sp.toString()}`);
}

export function fetchGraph(params?: {
  center?: string;
  depth?: number;
  include_tags?: boolean;
  include_folders?: boolean;
  include_attachments?: boolean;
  include_unresolved?: boolean;
  connected_only?: boolean;
  q?: string;
  limit?: number;
}): Promise<GraphPayload> {
  const sp = new URLSearchParams();
  if (params?.center) sp.set("center", params.center);
  if (params?.depth) sp.set("depth", String(params.depth));
  if (params?.include_tags !== undefined) sp.set("include_tags", String(params.include_tags));
  if (params?.include_folders !== undefined) sp.set("include_folders", String(params.include_folders));
  if (params?.include_attachments !== undefined) sp.set("include_attachments", String(params.include_attachments));
  if (params?.include_unresolved !== undefined) sp.set("include_unresolved", String(params.include_unresolved));
  if (params?.connected_only !== undefined) sp.set("connected_only", String(params.connected_only));
  if (params?.q) sp.set("q", params.q);
  if (params?.limit) sp.set("limit", String(params.limit));
  const qs = sp.toString();
  return requestJson<GraphPayload>(`/api/graph${qs ? `?${qs}` : ""}`);
}

export async function streamAsk(
  payload: {
    query: string;
    folder?: string | null;
    top_k?: number;
    history?: Array<{ role: string; content: string }>;
    use_semantic?: boolean;
    use_keyword?: boolean;
    use_graph?: boolean;
    model?: string;
  },
  handlers: {
    onStatus?: (phase: "retrieving" | "generating") => void;
    onSources?: (sources: SourceItem[], evidence: EvidencePassage[]) => void;
    onToken?: (token: string) => void;
    onDone?: (data: { answer: string; model: string; elapsed_seconds: number }) => void;
    onError?: (message: string) => void;
  },
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok || !response.body) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = await response.json();
      detail = err.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      let eventType = "message";
      const dataLines: string[] = [];

      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (!dataLines.length) continue;
      const raw = dataLines.join("\n");
      let parsed: any;
      try {
        parsed = JSON.parse(raw);
      } catch {
        continue;
      }

      if (eventType === "status" && parsed.phase) {
        handlers.onStatus?.(parsed.phase);
      } else if (eventType === "sources") {
        handlers.onSources?.(parsed.sources || [], parsed.evidence || []);
      } else if (eventType === "token" && typeof parsed.token === "string") {
        handlers.onToken?.(parsed.token);
      } else if (eventType === "done") {
        handlers.onDone?.(parsed);
      } else if (eventType === "error") {
        handlers.onError?.(parsed.message || "Unknown stream error");
      }
    }
  }
}
