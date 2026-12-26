"use client";

import { type ReactNode, useEffect, useState } from "react";
import type { EvalResults, Interval } from "@/lib/types";
import { useSession } from "./shell";

type State =
  | { kind: "loading" }
  | { kind: "empty" }
  | { kind: "error"; message: string }
  | { kind: "ready"; results: EvalResults };

export function Evaluation() {
  const session = useSession();
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const abort = new AbortController();
    session.results(abort.signal).then(
      (results) => setState(results ? { kind: "ready", results } : { kind: "empty" }),
      (error: Error) => {
        if (!abort.signal.aborted) setState({ kind: "error", message: error.message });
      },
    );
    return () => abort.abort();
  }, [session]);

  return (
    <main className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-10 px-4 py-8 sm:px-6">
        <h1 className="text-2xl font-semibold tracking-tight">Evaluation</h1>
        {state.kind === "loading" && (
          <p role="status" className="text-muted">
            Loading results…
          </p>
        )}
        {state.kind === "error" && (
          <p role="alert" className="text-danger">
            {state.message}
          </p>
        )}
        {state.kind === "empty" && <Empty />}
        {state.kind === "ready" && <Report {...state.results} />}
      </div>
    </main>
  );
}

function Empty() {
  return (
    <div className="max-w-prose space-y-4">
      <h2 className="text-lg font-medium">No results yet</h2>
      <p>
        A full evaluation has not been run, so there are no numbers to show. This page fills in when{" "}
        <code className="font-mono text-sm">evals/results.json</code> exists.
      </p>
      <p>It will compare six search setups on the same questions:</p>
      <ul className="list-disc space-y-1 pl-5">
        <li>keyword search (BM25), meaning search (dense), and both fused with RRF</li>
        <li>full multimodal search with vectors stored as fp32, int8 and 1-bit</li>
      </ul>
      <p>To produce the results, embed the pages on a Kaggle T4, upload them, then run:</p>
      <pre className="overflow-x-auto rounded-md border border-line bg-surface p-3 font-mono text-sm">
        uv run python -m evals.run_ablation --full
      </pre>
    </div>
  );
}

const TH = "py-2 pr-5 text-left font-medium align-bottom";
const TD = "border-t border-line py-2 pr-5 tabular-nums";

function Score({ mean, low, high }: Interval) {
  return (
    <>
      {mean.toFixed(3)}{" "}
      <span className="text-sm whitespace-nowrap text-muted">
        {low.toFixed(3)}–{high.toFixed(3)}
      </span>
    </>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-lg font-medium">{title}</h2>
      {children}
    </section>
  );
}

function Report({ dataset, runs, security, ...run }: EvalResults) {
  const leaks = security.cross_tenant_leaks;
  return (
    <>
      <Section title="Search quality">
        <p className="max-w-prose text-muted">
          {dataset.questions.toLocaleString("en")} questions over {dataset.pages.toLocaleString("en")}{" "}
          pages from {dataset.name} ({dataset.license}). Small figures are 95% intervals; when two
          overlap, the difference may be chance.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr>
                <th className={TH}>Setup</th>
                <th className={TH}>nDCG@5</th>
                <th className={TH}>Recall@5</th>
                <th className={TH}>MRR@10</th>
                <th className={TH}>p50 / p95 ms</th>
                <th className={TH}>Page vectors</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id}>
                  <td className={TD}>{r.label}</td>
                  <td className={TD}>
                    <Score {...r.metrics.ndcg_5} />
                  </td>
                  <td className={TD}>
                    <Score {...r.metrics.recall_5} />
                  </td>
                  <td className={TD}>
                    <Score {...r.metrics.mrr_10} />
                  </td>
                  <td className={TD}>
                    {r.latency_ms.p50.toFixed(0)} / {r.latency_ms.p95.toFixed(0)}
                  </td>
                  <td className={TD}>
                    {r.vector_megabytes === null ? "–" : `${r.vector_megabytes.toFixed(1)} MB`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Security">
        <p className={leaks === 0 ? "" : "font-medium text-danger"}>
          {leaks === 0 ? "No" : leaks.toLocaleString("en")} cross-tenant or cross-role results in{" "}
          {security.searches_checked.toLocaleString("en")} searches.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr>
                <th className={TH}>OWASP LLM Top 10, 2026</th>
                <th className={TH}>Tests passed</th>
                <th className={TH}>Tests failed</th>
              </tr>
            </thead>
            <tbody>
              {security.suites.map((suite) => (
                <tr key={suite.id}>
                  <td className={TD}>
                    {suite.id} {suite.title}
                  </td>
                  <td className={TD}>{suite.passed}</td>
                  <td className={`${TD} ${suite.failed ? "font-medium text-danger" : ""}`}>
                    {suite.failed}
                  </td>
                </tr>
              ))}
              {security.not_covered.map((risk) => (
                <tr key={risk.id} className="text-muted">
                  <td className={TD}>
                    {risk.id} {risk.title}
                  </td>
                  <td colSpan={2} className={TD}>
                    Not covered
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="How this was measured">
        <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[max-content_1fr]">
          {[
            ["Run", new Date(run.generated_at).toLocaleString("en-GB")],
            ["Code", run.git_commit.slice(0, 12)],
            ["Hardware", run.hardware],
            ["Dataset revision", dataset.revision.slice(0, 12)],
            ...Object.entries(run.models),
          ].map(([name, value]) => (
            <div key={name} className="contents">
              <dt className="text-muted">{name}</dt>
              <dd className="break-words">{value}</dd>
            </div>
          ))}
        </dl>
        <ul className="max-w-prose list-disc space-y-1 pl-5 text-sm text-muted">
          {run.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </Section>
    </>
  );
}
