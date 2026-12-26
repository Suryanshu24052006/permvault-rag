// Mirrors packages/core/permvault_core/schemas.py. Change both together.

export type Mode = "bm25" | "dense" | "hybrid" | "multimodal";
export type ChunkKind = "text" | "table" | "picture";
export type StageName = "bm25" | "dense" | "visual" | "rrf" | "rerank";
export type DemoUser = "user_finance" | "user_intern" | "admin";

export interface BBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Citation {
  chunk_id: string;
  doc_id: string;
  title: string;
  page: number;
  kind: ChunkKind;
  bbox: BBox;
  snippet: string;
}

export interface StageScores {
  bm25: number | null;
  dense: number | null;
  visual: number | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  visual_rank: number | null;
  rrf: number;
  rerank: number | null;
}

export interface SearchHit {
  doc_id: string;
  title: string;
  page: number;
  chunks: Citation[];
  scores: StageScores;
}

export interface StageLatency {
  stage: StageName;
  state: "ran" | "disabled";
  ms: number | null;
  p50_ms: number | null;
  p95_ms: number | null;
}

export interface SearchResponse {
  hits: SearchHit[];
  stages: StageLatency[];
}

export interface Answer {
  status: "answered" | "abstained";
  text: string;
  citations: Citation[];
  abstain_reason: "no_evidence" | "budget_exhausted" | "invalid_output" | null;
}

export interface FinalEvent {
  answer: Answer;
  usage: { prompt_tokens: number; completion_tokens: number; retrievals: number };
  latency_ms: number;
}

export type QueryEvent =
  | { event: "status"; data: { node: string; attempt: number } }
  | { event: "retrieval"; data: SearchResponse }
  | { event: "token"; data: { text: string } }
  | { event: "final"; data: FinalEvent }
  | { event: "error"; data: { code: string; message: string } };

export interface DocumentSummary {
  doc_id: string;
  title: string;
  page_count: number;
}

export interface PageChunk {
  chunk_id: string;
  kind: ChunkKind;
  text: string;
  table_otsl: string | null;
  heading_path: string;
  bbox: BBox;
}

export interface PageView extends DocumentSummary {
  page: number;
  width: number;
  height: number;
  chunks: PageChunk[];
}

export interface DemoToken {
  token: string;
  expires_in: number;
  user: DemoUser;
  tenant_id: string;
  roles: string[];
}

export interface Interval {
  mean: number;
  low: number;
  high: number;
}

export interface EvalRun {
  id: string;
  label: string;
  storage: "fp32" | "int8" | "bin" | null;
  metrics: { ndcg_5: Interval; recall_5: Interval; mrr_10: Interval };
  latency_ms: { p50: number; p95: number };
  vector_megabytes: number | null;
}

export interface EvalResults {
  kind: "full";
  generated_at: string;
  git_commit: string;
  hardware: string;
  notes: string[];
  dataset: { name: string; revision: string; license: string; questions: number; pages: number };
  models: Record<string, string>;
  runs: EvalRun[];
  security: {
    cross_tenant_leaks: number;
    searches_checked: number;
    suites: { id: string; title: string; passed: number; failed: number }[];
    not_covered: { id: string; title: string }[];
  };
}
