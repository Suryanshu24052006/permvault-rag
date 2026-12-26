"use client";

import { useEffect, useRef, useState } from "react";
import { parseTable } from "@/lib/table";
import type { PageChunk, PageView } from "@/lib/types";
import { useSession } from "./shell";

export interface Target {
  docId: string;
  page: number;
  chunkId: string | null;
}

interface Loaded {
  key: string;
  view: PageView;
  image: string;
}

export function PageViewer({
  target,
  onNavigate,
}: {
  target: Target | null;
  onNavigate: (target: Target) => void;
}) {
  const session = useSession();
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [failed, setFailed] = useState<{ key: string; message: string } | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const docId = target?.docId;
  const page = target?.page;
  const key = `${docId}/${page}`;

  useEffect(() => {
    if (!docId || !page) return;
    const abort = new AbortController();
    let url: string | null = null;
    Promise.all([
      session.page(docId, page, abort.signal),
      session.pageImage(docId, page, abort.signal),
    ]).then(
      ([view, blob]) => {
        if (abort.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setLoaded({ key, view, image: url });
        setFailed(null);
      },
      (error: Error) => {
        if (!abort.signal.aborted) setFailed({ key, message: error.message });
      },
    );
    return () => {
      abort.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [session, docId, page, key]);

  if (!target) {
    return (
      <section aria-label="Page" className="grid min-h-64 place-items-center p-6">
        <p className="max-w-sm text-center text-muted">
          Open a document or a citation to see the page, with the quoted passage marked on it.
        </p>
      </section>
    );
  }
  if (failed?.key === key) {
    return (
      <section aria-label="Page" className="grid min-h-64 place-items-center p-6">
        <p role="alert" className="text-danger">
          {failed.message}
        </p>
      </section>
    );
  }
  if (loaded?.key !== key) {
    return (
      <section aria-label="Page" className="grid min-h-64 place-items-center p-6">
        <p role="status" className="text-muted">
          Loading page…
        </p>
      </section>
    );
  }

  const { view, image } = loaded;
  const select = (chunkId: string) => onNavigate({ ...target, chunkId });
  const go = (next: number) => onNavigate({ docId: target.docId, page: next, chunkId: null });
  const step = "rounded-md border border-line px-3 py-1 text-sm hover:bg-surface disabled:opacity-40";
  return (
    <section aria-label="Page" className="flex min-h-0 flex-col">
      <div className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3 sm:px-6">
        <h2 className="mr-auto font-medium">{view.title}</h2>
        <button type="button" className={step} disabled={view.page <= 1} onClick={() => go(view.page - 1)}>
          Previous
        </button>
        <span className="text-sm text-muted">
          Page {view.page} of {view.page_count}
        </span>
        <button
          type="button"
          className={step}
          disabled={view.page >= view.page_count}
          onClick={() => go(view.page + 1)}
        >
          Next
        </button>
      </div>
      <div className="grid min-h-0 flex-1 xl:grid-cols-[3fr_2fr] max-xl:overflow-y-auto">
        <div className="min-h-0 p-4 sm:p-6 xl:overflow-y-auto">
          <div className="relative mx-auto max-w-3xl shadow-sm ring-1 ring-line">
            {/* A blob fetched with the caller's token, so next/image cannot be used. */}
            <img
              src={image}
              alt={`${view.title}, page ${view.page}`}
              width={view.width}
              height={view.height}
              className="block h-auto w-full bg-white"
            />
            {view.chunks.map((chunk) => (
              <Box
                key={chunk.chunk_id}
                chunk={chunk}
                state={
                  chunk.chunk_id === target.chunkId
                    ? "selected"
                    : chunk.chunk_id === hovered
                      ? "hovered"
                      : "idle"
                }
                onHover={setHovered}
                onSelect={select}
              />
            ))}
          </div>
        </div>
        <div className="min-h-0 border-line p-4 max-xl:border-t sm:p-6 xl:overflow-y-auto xl:border-l">
          <h3 className="font-medium">Text the search reads</h3>
          {view.chunks.length === 0 && (
            <p className="mt-2 text-muted">No text was found on this page.</p>
          )}
          <ol className="mt-3 space-y-3">
            {view.chunks.map((chunk) => (
              <ChunkItem
                key={chunk.chunk_id}
                chunk={chunk}
                selected={chunk.chunk_id === target.chunkId}
                hovered={chunk.chunk_id === hovered}
                onHover={setHovered}
                onSelect={select}
              />
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}

const PAD = 0.006;

function Box({
  chunk,
  state,
  onHover,
  onSelect,
}: {
  chunk: PageChunk;
  state: "idle" | "hovered" | "selected";
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
}) {
  const { x0, y0, x1, y1 } = chunk.bbox;
  const percent = (n: number) => `${Math.min(1, Math.max(0, n)) * 100}%`;
  return (
    <button
      type="button"
      // The text list offers the same action to keyboard and screen-reader users.
      tabIndex={-1}
      aria-hidden
      data-state={state}
      onMouseEnter={() => onHover(chunk.chunk_id)}
      onMouseLeave={() => onHover(null)}
      onClick={() => onSelect(chunk.chunk_id)}
      style={{
        left: percent(x0 - PAD),
        top: percent(y0 - PAD),
        width: percent(x1 - x0 + 2 * PAD),
        height: percent(y1 - y0 + 2 * PAD),
      }}
      className={`absolute rounded-xs border transition-colors data-[state=hovered]:border-mark data-[state=hovered]:bg-mark/15 data-[state=selected]:border-2 data-[state=selected]:border-mark data-[state=selected]:bg-mark/25 ${
        chunk.kind === "table" ? "border-dashed border-[#0b6153]/70" : "border-transparent"
      }`}
    />
  );
}

function ChunkItem({
  chunk,
  selected,
  hovered,
  onHover,
  onSelect,
}: {
  chunk: PageChunk;
  selected: boolean;
  hovered: boolean;
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
}) {
  const item = useRef<HTMLLIElement>(null);
  const table = chunk.kind === "table" ? parseTable(chunk.text) : null;

  useEffect(() => {
    if (selected) item.current?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  return (
    <li
      ref={item}
      onMouseEnter={() => onHover(chunk.chunk_id)}
      onMouseLeave={() => onHover(null)}
      className={`border-l-4 pl-3 ${selected || hovered ? "border-mark" : "border-line"}`}
    >
      <button
        type="button"
        aria-pressed={selected}
        onClick={() => onSelect(chunk.chunk_id)}
        className="text-left text-sm text-muted hover:text-ink"
      >
        {chunk.heading_path || "No heading"}
        {chunk.kind !== "text" && ` (${chunk.kind})`}
      </button>
      {table ? (
        <div className="mt-1 overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr>
                {table.header.map((cell, i) => (
                  <th key={i} className="border-b border-line py-1 pr-3 text-left font-medium">
                    {cell}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.map((row, r) => (
                <tr key={r}>
                  {row.map((cell, i) => (
                    <td key={i} className="border-b border-line py-1 pr-3">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="text-sm break-words whitespace-pre-wrap">{chunk.text}</p>
      )}
    </li>
  );
}
