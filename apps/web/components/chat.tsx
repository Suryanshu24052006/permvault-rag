"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
import type { Citation, DocumentSummary, Mode } from "@/lib/types";
import { useSession } from "./shell";
import type { Turn } from "./workbench";

const MODES: { id: Mode; label: string }[] = [
  { id: "multimodal", label: "Full search" },
  { id: "hybrid", label: "Keyword + meaning" },
  { id: "bm25", label: "Keyword only" },
  { id: "dense", label: "Meaning only" },
];

const EXAMPLES = [
  "What was the operating margin in Q3?",
  "What is the chief executive's base salary?",
  "How many days of paid holiday do interns get?",
];

interface Props {
  turns: Turn[];
  documents: DocumentSummary[] | null;
  documentsError: string | null;
  mode: Mode;
  busy: boolean;
  selected: string | null;
  onMode: (mode: Mode) => void;
  onAsk: (question: string) => void;
  onStop: () => void;
  onCite: (citation: Citation) => void;
  onOpen: (docId: string) => void;
}

export function Chat(props: Props) {
  const { turns, busy, onAsk } = props;
  const [draft, setDraft] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const progress = turns.at(-1);

  useEffect(() => {
    if (progress) end.current?.scrollIntoView({ block: "nearest" });
  }, [progress]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const question = draft.trim();
    if (!question || busy) return;
    setDraft("");
    onAsk(question);
  };

  return (
    <section
      aria-label="Questions"
      className="flex min-h-0 flex-col border-line bg-surface max-lg:border-b lg:border-r"
    >
      <div className="min-h-0 flex-1 space-y-8 overflow-y-auto p-4 sm:p-6">
        <Library {...props} />
        {turns.length === 0 && (
          <div>
            <h2 className="font-medium">Try a question, then switch role and ask again</h2>
            <ul className="mt-2 space-y-1">
              {EXAMPLES.map((question) => (
                <li key={question}>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onAsk(question)}
                    className="text-left text-accent underline decoration-1 underline-offset-4 hover:decoration-2"
                  >
                    {question}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {turns.map((turn) => (
          <TurnView key={turn.id} turn={turn} selected={props.selected} onCite={props.onCite} />
        ))}
        <div ref={end} />
      </div>

      <form onSubmit={submit} className="space-y-2 border-t border-line p-4 sm:px-6">
        <label htmlFor="question" className="sr-only">
          Question
        </label>
        <textarea
          id="question"
          rows={2}
          maxLength={2000}
          value={draft}
          placeholder="Ask about your documents"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
          }}
          className="block w-full resize-none rounded-md border border-line bg-paper px-3 py-2 placeholder:text-muted"
        />
        <div className="flex items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-sm text-muted">
            Search
            <select
              value={props.mode}
              onChange={(e) => props.onMode(e.target.value as Mode)}
              className="rounded-md border border-line bg-surface px-2 py-1.5 text-ink"
            >
              {MODES.map(({ id, label }) => (
                <option key={id} value={id}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          {busy ? (
            <button
              type="button"
              onClick={props.onStop}
              className="rounded-md border border-line px-4 py-1.5 hover:bg-paper"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!draft.trim()}
              className="rounded-md bg-accent px-4 py-1.5 font-medium text-accent-ink disabled:opacity-50"
            >
              Ask
            </button>
          )}
        </div>
      </form>
    </section>
  );
}

function Library({ documents, documentsError, onOpen }: Props) {
  const session = useSession();
  return (
    <div>
      <h2 className="font-medium">Documents you can open</h2>
      <p className="text-sm text-muted">
        Tenant {session.tenant}, role {session.roles.join(", ")}
      </p>
      {documentsError && (
        <p role="alert" className="mt-2 text-danger">
          {documentsError}
        </p>
      )}
      {documents?.length === 0 && (
        <p className="mt-2 text-muted">No documents are shared with this role.</p>
      )}
      <ul className="mt-2 divide-y divide-line border-y border-line empty:hidden">
        {documents?.map((doc) => (
          <li key={doc.doc_id}>
            <button
              type="button"
              onClick={() => onOpen(doc.doc_id)}
              className="flex w-full items-baseline justify-between gap-4 py-2 text-left hover:text-accent"
            >
              <span>{doc.title}</span>
              <span className="shrink-0 text-sm text-muted">
                {doc.page_count} {doc.page_count === 1 ? "page" : "pages"}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function TurnView({
  turn,
  selected,
  onCite,
}: {
  turn: Turn;
  selected: string | null;
  onCite: (citation: Citation) => void;
}) {
  const { final, error, text } = turn;
  return (
    <article>
      <h3 className="font-semibold break-words">{turn.question}</h3>
      <div aria-live="polite" className="mt-2">
        {/* Plain text on purpose: model output is never treated as HTML or Markdown. */}
        {text && (
          <p
            className={`break-words whitespace-pre-wrap ${final?.answer.status === "abstained" ? "text-muted" : ""}`}
          >
            {text.trimEnd()}
          </p>
        )}
        {error && <p className="text-danger">{error}</p>}
        {!final && !error && !text && <p className="text-muted">{turn.progress}…</p>}
      </div>
      {final && final.answer.citations.length > 0 && (
        <ul className="mt-3 space-y-1.5">
          {final.answer.citations.map((c) => (
            <li key={c.chunk_id}>
              <button
                type="button"
                aria-pressed={selected === c.chunk_id}
                onClick={() => onCite(c)}
                className="border-l-4 border-line py-0.5 pl-3 text-left text-sm hover:border-mark aria-pressed:border-mark"
              >
                {c.title}, page {c.page}
                {c.kind === "table" && " (table)"}
              </button>
            </li>
          ))}
        </ul>
      )}
      {final && (
        <p className="mt-2 text-sm text-muted">
          {final.usage.retrievals} {final.usage.retrievals === 1 ? "search" : "searches"},{" "}
          {(final.latency_ms / 1000).toFixed(1)} s
        </p>
      )}
    </article>
  );
}
