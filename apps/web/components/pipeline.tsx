"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Colors, SceneHandle, StationId } from "@/lib/scene";
import type { FinalEvent, SearchResponse } from "@/lib/types";
import { useSession } from "./shell";

const STEPS: { id: StationId; name: string; text: string }[] = [
  {
    id: "documents",
    name: "Documents",
    text: "Each page is stored three ways: its text, its tables and a picture of the page.",
  },
  {
    id: "access",
    name: "Access gate",
    text: "Your company and role become a filter before any search runs. Pages outside it are never searched, scored or counted.",
  },
  {
    id: "search",
    name: "Three searches",
    text: "BM25 matches words, dense vectors match meaning, and ColQwen2 matches parts of the page picture.",
  },
  {
    id: "fusion",
    name: "Rank fusion",
    text: "Reciprocal rank fusion merges the lists. A page near the top of several lists wins.",
  },
  {
    id: "rerank",
    name: "Reranker",
    text: "A cross-encoder reads the question next to each candidate and puts the best first.",
  },
  {
    id: "llm",
    name: "Language model",
    text: "The model sees only the pages that passed the gate, marked as untrusted. It checks whether they are enough, then writes. This demo uses a simple offline stand-in unless a model is connected.",
  },
  {
    id: "answer",
    name: "Answer",
    text: "Every citation must be a page the model was shown. If the evidence is weak or a check fails, it declines to answer.",
  },
];

const QUESTIONS = [
  "What was the operating margin in Q3?",
  "What is the chief executive's base salary?",
  "How many days of paid holiday do interns get?",
];

const STEP_MS = 1600;

interface Run {
  search: SearchResponse;
  final: FinalEvent;
}

function facts(id: StationId, { search, final }: Run, roles: string[]): string {
  const stage = (name: string) => {
    const found = search.stages.find((s) => s.stage === name);
    return found?.ms == null ? "off" : `${found.ms.toFixed(1)} ms`;
  };
  const { usage, answer } = final;
  switch (id) {
    case "documents":
      return "";
    case "access":
      return `Filtered for role: ${roles.join(", ")}`;
    case "search":
      return `BM25 ${stage("bm25")}, dense ${stage("dense")}, ColQwen2 ${stage("visual")}`;
    case "fusion":
      return `${stage("rrf")}, ${search.hits.length} pages kept`;
    case "rerank":
      return stage("rerank");
    case "llm":
      return `${usage.prompt_tokens + usage.completion_tokens} tokens, ${usage.retrievals} ${usage.retrievals === 1 ? "search" : "searches"}`;
    case "answer":
      return answer.text;
  }
}

/** Reads theme colours as plain rgb, which light-dark() variables do not give directly. */
function themeColors(host: HTMLElement): Colors {
  const probe = document.createElement("span");
  host.append(probe);
  const read = (name: string) => {
    probe.style.color = `var(--${name})`;
    return getComputedStyle(probe).color;
  };
  const colors = {
    background: read("paper"),
    surface: read("surface"),
    ink: read("ink"),
    muted: read("muted"),
    accent: read("accent"),
    mark: read("mark"),
  };
  probe.remove();
  return colors;
}

export function Pipeline() {
  const session = useSession();
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef(new Map<StationId, HTMLElement>());
  const steps = useRef(new Map<StationId, HTMLElement>());
  const scene = useRef<SceneHandle | null>(null);
  const abort = useRef<AbortController | null>(null);
  const [active, setActive] = useState<StationId | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  const [question, setQuestion] = useState(QUESTIONS[0]!);
  const [run, setRun] = useState<Run | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pick = useCallback((id: StationId | null) => {
    setActive(id);
    scene.current?.select(id);
    // On a phone the list is below the scene, and following it would scroll the scene away.
    if (id && matchMedia("(min-width: 1024px)").matches) {
      steps.current.get(id)?.scrollIntoView({ block: "nearest" });
    }
  }, []);

  useEffect(() => {
    let gone = false;
    const dark = matchMedia("(prefers-color-scheme: dark)");
    const build = async () => {
      const { createScene } = await import("@/lib/scene"); // three.js loads only on this page
      if (gone || !canvas.current || !host.current) return;
      scene.current?.dispose();
      try {
        scene.current = createScene({
          canvas: canvas.current,
          labels: labels.current,
          colors: themeColors(host.current),
          still: matchMedia("(prefers-reduced-motion: reduce)").matches,
          onSelect: pick,
        });
      } catch {
        setUnsupported(true); // no WebGL; the steps beside the scene still explain everything
      }
    };
    build();
    dark.addEventListener("change", build);
    return () => {
      gone = true;
      dark.removeEventListener("change", build);
      scene.current?.dispose();
      scene.current = null;
      abort.current?.abort();
    };
  }, [pick]);

  const play = async () => {
    const control = new AbortController();
    abort.current = control;
    setBusy(true);
    setError(null);
    setRun(null);
    pick("documents");
    try {
      let search: SearchResponse | null = null;
      let final: FinalEvent | null = null;
      for await (const { event, data } of session.query(question, "multimodal", control.signal)) {
        if (event === "retrieval") search = data;
        else if (event === "final") final = data;
        else if (event === "error") throw new Error(data.message);
      }
      if (!search || !final) throw new Error("The connection closed before the answer was ready.");
      setRun({ search, final });
      for (const { id } of STEPS) {
        pick(id);
        await new Promise((resolve) => setTimeout(resolve, STEP_MS));
        if (control.signal.aborted) return;
      }
    } catch (reason) {
      if (!control.signal.aborted) {
        setError(reason instanceof Error ? reason.message : "Something went wrong.");
      }
    } finally {
      if (!control.signal.aborted) setBusy(false);
    }
  };

  return (
    <main className="grid min-h-0 flex-1 lg:grid-cols-[5fr_minmax(20rem,2fr)]">
      <div ref={host} className="relative h-[55dvh] min-h-72 overflow-hidden lg:h-auto">
        <canvas
          ref={canvas}
          className="absolute inset-0 size-full cursor-grab active:cursor-grabbing"
          role="img"
          aria-label="3D model of the pipeline. The same steps are listed as text."
        />
        {!unsupported &&
          STEPS.map(({ id, name }) => (
            <span
              key={id}
              aria-hidden
              ref={(node) => {
                if (node) labels.current.set(id, node);
                else labels.current.delete(id);
              }}
              className={`pointer-events-none absolute top-0 left-0 rounded-sm bg-surface px-2 py-0.5 text-sm whitespace-nowrap ring-1 ring-line ${
                active && active !== id ? "max-lg:hidden" : ""
              } ${active === id ? "font-semibold" : ""}`}
            >
              {name}
            </span>
          ))}
        {unsupported && (
          <p className="absolute inset-0 grid place-items-center p-6 text-center text-muted">
            This browser cannot show 3D graphics. The steps are listed here as text.
          </p>
        )}
        {active && !unsupported && (
          <button
            type="button"
            onClick={() => pick(null)}
            className="absolute bottom-4 left-4 rounded-md border border-line bg-surface px-3 py-1.5 text-sm hover:bg-paper"
          >
            Show everything
          </button>
        )}
      </div>

      <section
        aria-label="Steps"
        className="min-h-0 space-y-5 overflow-y-auto border-line bg-surface p-4 max-lg:border-t sm:p-6 lg:border-l"
      >
        <div>
          <h1 className="text-lg font-semibold">How a question is answered</h1>
          <p className="mt-1 text-muted">
            Drag to turn, scroll to zoom, or choose a step. Ask a question to see the timings of a
            real run.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <select
            aria-label="Question"
            value={question}
            disabled={busy}
            onChange={(e) => setQuestion(e.target.value)}
            className="min-w-0 flex-1 rounded-md border border-line bg-paper px-2 py-1.5"
          >
            {QUESTIONS.map((q) => (
              <option key={q}>{q}</option>
            ))}
          </select>
          <button
            type="button"
            disabled={busy}
            onClick={play}
            className="rounded-md bg-accent px-4 py-1.5 font-medium text-accent-ink disabled:opacity-50"
          >
            {busy ? "Running" : "Ask"}
          </button>
        </div>
        {error && (
          <p role="alert" className="text-danger">
            {error}
          </p>
        )}
        <ol className="space-y-1">
          {STEPS.map(({ id, name, text }) => {
            const detail = run && facts(id, run, session.roles);
            return (
              <li
                key={id}
                ref={(node) => {
                  if (node) steps.current.set(id, node);
                  else steps.current.delete(id);
                }}
              >
                <button
                  type="button"
                  aria-pressed={active === id}
                  onClick={() => pick(active === id ? null : id)}
                  className="w-full border-l-4 border-line py-1.5 pl-3 text-left hover:border-mark aria-pressed:border-mark"
                >
                  <span className="font-medium">{name}</span>
                  <span className="block text-sm text-muted">{text}</span>
                  {detail && <span className="mt-0.5 block text-sm break-words">{detail}</span>}
                </button>
              </li>
            );
          })}
        </ol>
      </section>
    </main>
  );
}
