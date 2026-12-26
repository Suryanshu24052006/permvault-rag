import { parseSse } from "./sse";
import type {
  DemoToken,
  DemoUser,
  DocumentSummary,
  EvalResults,
  Mode,
  PageView,
  QueryEvent,
} from "./types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, cache: "no-store" });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "unreachable", "The API is not reachable. Check that it is running.");
  }
  if (response.ok) return response;
  const body = (await response.json().catch(() => null)) as {
    code?: string;
    message?: string;
  } | null;
  throw new ApiError(
    response.status,
    body?.code ?? "unknown",
    body?.message ?? `The request failed (${response.status}).`,
  );
}

/** One signed-in demo identity. Its token is kept in memory only and renewed when it expires. */
export class Session {
  private constructor(private current: DemoToken) {}

  static async open(user: DemoUser): Promise<Session> {
    return new Session(await Session.issue(user));
  }

  private static async issue(user: DemoUser): Promise<DemoToken> {
    const response = await send("/v1/demo/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user }),
    });
    return (await response.json()) as DemoToken;
  }

  get tenant(): string {
    return this.current.tenant_id;
  }

  get roles(): string[] {
    return this.current.roles;
  }

  private async request(path: string, init: RequestInit = {}): Promise<Response> {
    const attempt = () =>
      send(path, {
        ...init,
        headers: { ...init.headers, Authorization: `Bearer ${this.current.token}` },
      });
    try {
      return await attempt();
    } catch (error) {
      if (!(error instanceof ApiError) || error.status !== 401) throw error;
      this.current = await Session.issue(this.current.user);
      return attempt();
    }
  }

  async documents(signal: AbortSignal): Promise<DocumentSummary[]> {
    return (await this.request("/v1/documents", { signal })).json();
  }

  async page(docId: string, page: number, signal: AbortSignal): Promise<PageView> {
    return (await this.request(`/v1/documents/${docId}/pages/${page}`, { signal })).json();
  }

  async pageImage(docId: string, page: number, signal: AbortSignal): Promise<Blob> {
    return (await this.request(`/v1/documents/${docId}/pages/${page}/image`, { signal })).blob();
  }

  /** null means no full evaluation has been run yet. */
  async results(signal: AbortSignal): Promise<EvalResults | null> {
    try {
      return (await this.request("/v1/evals/results", { signal })).json();
    } catch (error) {
      if (error instanceof ApiError && error.code === "results_not_generated") return null;
      throw error;
    }
  }

  async *query(question: string, mode: Mode, signal: AbortSignal): AsyncGenerator<QueryEvent> {
    const response = await this.request("/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode, debug: true }),
      signal,
    });
    if (!response.body) throw new ApiError(0, "no_stream", "The answer could not be streamed.");
    const reader = response.body.getReader();
    async function* bytes() {
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) return;
          yield value;
        }
      } finally {
        reader.releaseLock();
      }
    }
    for await (const { event, data } of parseSse(bytes())) {
      yield { event, data: JSON.parse(data) } as QueryEvent;
    }
  }
}
