"use client";

import type { SearchResponse, StageLatency, StageName } from "@/lib/types";

const STAGES: Record<StageName, string> = {
  bm25: "BM25",
  dense: "Dense",
  visual: "ColQwen2",
  rrf: "RRF",
  rerank: "Cross-encoder",
};

const number = (value: number | null, digits: number) =>
  value === null ? "–" : value.toFixed(digits);

const ranked = (score: number | null, rank: number | null, digits: number) =>
  score === null || rank === null ? "–" : `${score.toFixed(digits)} (#${rank})`;

export function DebugDrawer({
  open,
  onToggle,
  question,
  retrieval,
  onOpenHit,
}: {
  open: boolean;
  onToggle: () => void;
  question: string | null;
  retrieval: SearchResponse | null;
  onOpenHit: (docId: string, page: number) => void;
}) {
  return (
    <section aria-label="Retrieval details" className="border-t border-line bg-surface">
      <button
        type="button"
        aria-expanded={open}
        aria-controls="retrieval-details"
        onClick={onToggle}
        className="flex w-full items-center gap-3 px-4 py-2 text-left text-sm font-medium hover:bg-paper sm:px-6"
      >
        <span aria-hidden className={`transition-transform ${open ? "rotate-90" : ""}`}>
          ›
        </span>
        Retrieval details
        {question && <span className="truncate font-normal text-muted">{question}</span>}
      </button>
      {open && (
        <div id="retrieval-details" className="max-h-[40dvh] overflow-auto px-4 pb-4 sm:px-6">
          {retrieval ? (
            <Details retrieval={retrieval} onOpenHit={onOpenHit} />
          ) : (
            <p className="py-2 text-muted">Ask a question to see how its pages were ranked.</p>
          )}
        </div>
      )}
    </section>
  );
}

const TH = "py-1.5 pr-4 text-left font-medium whitespace-nowrap";
const TD = "border-t border-line py-1.5 pr-4 whitespace-nowrap tabular-nums";

function Details({
  retrieval,
  onOpenHit,
}: {
  retrieval: SearchResponse;
  onOpenHit: (docId: string, page: number) => void;
}) {
  return (
    <div className="grid gap-8 text-sm xl:grid-cols-[3fr_2fr]">
      <div className="overflow-x-auto">
        <table className="w-full">
          <caption className="pb-1 text-left text-muted">
            Pages in final order. Each stage shows its score, with its rank in brackets.
          </caption>
          <thead>
            <tr>
              <th className={TH}>Page</th>
              {Object.values(STAGES).map((label) => (
                <th key={label} className={TH}>
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {retrieval.hits.map(({ doc_id, page, title, scores }) => (
              <tr key={`${doc_id}/${page}`}>
                <td className={TD}>
                  <button
                    type="button"
                    onClick={() => onOpenHit(doc_id, page)}
                    className="text-accent hover:underline"
                  >
                    {title}, p. {page}
                  </button>
                </td>
                <td className={TD}>{ranked(scores.bm25, scores.bm25_rank, 2)}</td>
                <td className={TD}>{ranked(scores.dense, scores.dense_rank, 3)}</td>
                <td className={TD}>{ranked(scores.visual, scores.visual_rank, 2)}</td>
                <td className={TD}>{scores.rrf.toFixed(4)}</td>
                <td className={TD}>{number(scores.rerank, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {retrieval.hits.length === 0 && (
          <p className="py-2 text-muted">No page you can access matched.</p>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full">
          <caption className="pb-1 text-left text-muted">
            Milliseconds per stage. p50 and p95 cover recent searches on this server.
          </caption>
          <thead>
            <tr>
              <th className={TH}>Stage</th>
              <th className={TH}>This search</th>
              <th className={TH}>p50</th>
              <th className={TH}>p95</th>
            </tr>
          </thead>
          <tbody>
            {retrieval.stages.map((stage) => (
              <LatencyRow key={stage.stage} {...stage} />
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function LatencyRow({ stage, state, ms, p50_ms, p95_ms }: StageLatency) {
  return (
    <tr>
      <td className={TD}>{STAGES[stage]}</td>
      {state === "disabled" ? (
        <td colSpan={3} className={`${TD} text-muted`}>
          Off
        </td>
      ) : (
        <>
          <td className={TD}>{number(ms, 1)}</td>
          <td className={TD}>{number(p50_ms, 1)}</td>
          <td className={TD}>{number(p95_ms, 1)}</td>
        </>
      )}
    </tr>
  );
}
