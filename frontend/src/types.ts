export type ViewMode = "chat" | "graph" | "discover" | "settings";
export type RetrievalMode = "hybrid" | "semantic" | "keyword" | "graph";

export interface HealthStatus {
  status: string;
  indexed: boolean;
  vault_path: string;
  notes: number;
  graph_nodes: number;
  graph_edges: number;
  embedding_chunks: number;
  embedding_model: string;
  last_indexed_at: string | null;
  ollama: {
    reachable: boolean;
    url: string;
    configured_model: string;
    models: string[];
    error?: string;
  };
}

export interface AppConfigPayload {
  vault: {
    path: string;
    excluded_directories: string[];
    watch_changes: boolean;
  };
  assistant: {
    provider: string;
    model: string;
    ollama_url: string;
    temperature: number;
    request_timeout: number;
  };
  retrieval: {
    max_files: number;
    max_context_chars: number;
  };
  storage: {
    directory: string;
  };
}

export interface MatchedChunk {
  heading: string;
  chunk_index: number;
  raw_text: string;
  score: number;
}

export interface SourceItem {
  citation_id: number;
  title: string;
  relative_path: string;
  score: number;
  content: string;
  semantic_score: number;
  keyword_score: number;
  graph_score: number;
  graph_reasons: string[];
  matched_chunks: MatchedChunk[];
  tags: string[];
  obsidian_url?: string | null;
}

export interface EvidencePassage {
  citation_id: number;
  title: string;
  relative_path: string;
  text: string;
  relevance_score: number;
  heading?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  evidence?: EvidencePassage[];
  model?: string;
  elapsedSeconds?: number;
  phase?: "retrieving" | "generating" | "done" | "error";
}

export interface SearchResultItem {
  id: string;
  title: string;
  relative_path: string;
  score: number;
  semantic_score: number;
  keyword_score: number;
  graph_score: number;
  title_match_score: number;
  tags: string[];
  headings: string[];
  matched_chunks: MatchedChunk[];
  graph_reasons: string[];
  excerpt: string;
  word_count: number;
  modified_at?: string;
  obsidian_url?: string | null;
}

export interface NoteSummary {
  id: string;
  title: string;
  relative_path: string;
  tags: string[];
  headings: string[];
  word_count: number;
  link_count: number;
  modified_at?: string;
  excerpt: string;
  obsidian_url?: string | null;
}

export interface NoteDetail {
  id: string;
  title: string;
  relative_path: string;
  body: string;
  frontmatter: Record<string, unknown>;
  aliases: string[];
  tags: string[];
  headings: string[];
  metadata: Record<string, unknown>;
  modified_at?: string;
  obsidian_url?: string | null;
  connections: {
    note_id: string;
    outgoing_links: Array<{ id: string; title: string; path: string; alias?: string }>;
    backlinks: Array<{ id: string; title: string; path: string; alias?: string }>;
    tags: string[];
    folders: string[];
    attachments: string[];
    unresolved: string[];
  };
}

export interface GraphNode {
  id: string;
  type: "note" | "tag" | "folder" | "attachment" | "unresolved_reference" | string;
  label: string;
  path: string;
  degree: number;
  word_count: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  relationship: string;
}

export interface GraphPayload {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: {
    total_nodes: number;
    total_edges: number;
    visible_nodes: number;
    visible_edges: number;
    node_types: Record<string, number>;
    relationships: Record<string, number>;
    isolated_notes: number;
    unresolved_references: number;
    note_links: number;
  };
}

export interface IndexResult {
  ingestion: {
    total_notes: number;
    added: number;
    changed: number;
    unchanged: number;
    removed: number;
    failed: number;
    generated_at: string;
  };
  graph: {
    nodes: number;
    edges: number;
    isolated_notes: number;
  };
  embeddings: {
    status: string;
    documents: number;
    chunks?: number;
    reused_notes?: number;
    encoded_notes?: number;
  };
}

export interface IndexJob {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  trigger: "manual" | "watcher" | string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  result: IndexResult | null;
  error: string | null;
}
