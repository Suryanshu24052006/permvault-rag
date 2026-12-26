"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Citation, DocumentSummary, FinalEvent, Mode, SearchResponse } from "@/lib/types";
import { Chat } from "./chat";
import { DebugDrawer } from "./debug-drawer";
import { PageViewer, type Target } from "./page-viewer";
import { useSession } from "./shell";

export interface Turn {
  id: number;
  question: string;
  progress: string;
  text: string;
  final: FinalEvent | null;
  retrieval: SearchResponse | null;
  error: string | null;
}

const PROGRESS: Record<string, string> = {
  retrieve: "Searching your documents",
  grade: "Checking the evidence",
  rewrite: "Trying different wording",
  generate: "Writing an answer",
  validate: "Checking the answer",
  abstain: "Finishing",
};

export function Workbench() {
  const session = useSession();
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [mode, setMode] = useState<Mode>("multimodal");
  const [target, setTarget] = useState<Target | null>(null);
  const [debugOpen, setDebugOpen] = useState(false);
  const running = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    session.documents(abort.signal).then(setDocuments, (error: Error) => {
      if (!abort.signal.aborted) setDocumentsError(error.message);
    });
    return () => {
      abort.abort();
      running.current?.abort(); // a role switch unmounts this and stops the answer
    };
  }, [session]);

  const cite = useCallback(
    (c: Citation) => setTarget({ docId: c.doc_id, page: c.page, chunkId: c.chunk_id }),
    [],
  );

  const ask = async (question: string) => {
    const abort = new AbortController();
    running.current = abort;
    setBusy(true);
    const id = Date.now();
    const update = (change: (turn: Turn) => Partial<Turn>) => {
      if (abort.signal.aborted) return;
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...change(t) } : t)));
    };
    setTurns((all) => [
      ...all,
      {
        id,
        question,
        progress: PROGRESS.retrieve ?? "",
        text: "",
        final: null,
        retrieval: null,
        error: null,
      },
    ]);
    try {
      let finished = false;
      for await (const { event, data } of session.query(question, mode, abort.signal)) {
        if (event === "status") {
          const again = data.node === "retrieve" && data.attempt > 1 ? ` (try ${data.attempt})` : "";
          update(() => ({ progress: `${PROGRESS[data.node] ?? "Working"}${again}` }));
        } else if (event === "retrieval") update(() => ({ retrieval: data }));
        else if (event === "token") update((t) => ({ text: t.text + data.text }));
        else if (event === "error") {
          finished = true;
          update(() => ({ error: data.message }));
        } else if (event === "final") {
          finished = true;
          update(() => ({ final: data }));
          const first = data.answer.citations[0];
          if (first && !abort.signal.aborted) cite(first);
        }
      }
      if (!finished) update(() => ({ error: "The connection closed before the answer was ready." }));
    } catch (error) {
      update(() => ({ error: error instanceof Error ? error.message : "Something went wrong." }));
    } finally {
      if (running.current === abort) {
        running.current = null;
        setBusy(false);
      }
    }
  };

  const stop = () => {
    running.current?.abort();
    running.current = null;
    setBusy(false);
    setTurns((all) => all.map((t) => (t.final || t.error ? t : { ...t, error: "Stopped." })));
  };

  const last = turns.findLast((t) => t.retrieval);
  return (
    <>
      <main className="grid min-h-0 flex-1 lg:grid-cols-[minmax(20rem,2fr)_5fr]">
        <Chat
          turns={turns}
          documents={documents}
          documentsError={documentsError}
          mode={mode}
          busy={busy}
          selected={target?.chunkId ?? null}
          onMode={setMode}
          onAsk={ask}
          onStop={stop}
          onCite={cite}
          onOpen={(docId) => setTarget({ docId, page: 1, chunkId: null })}
        />
        <PageViewer target={target} onNavigate={setTarget} />
      </main>
      <DebugDrawer
        open={debugOpen}
        onToggle={() => setDebugOpen((o) => !o)}
        question={last?.question ?? null}
        retrieval={last?.retrieval ?? null}
        onOpenHit={(docId, page) => setTarget({ docId, page, chunkId: null })}
      />
    </>
  );
}
