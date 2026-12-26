"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  createContext,
  Fragment,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { Session } from "@/lib/api";
import type { DemoUser } from "@/lib/types";

const USERS: { id: DemoUser; label: string }[] = [
  { id: "user_finance", label: "Finance" },
  { id: "user_intern", label: "Intern" },
  { id: "admin", label: "Admin" },
];

const SessionContext = createContext<Session | null>(null);

export function useSession(): Session {
  const session = useContext(SessionContext);
  if (!session) throw new Error("useSession needs an open session");
  return session;
}

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname().replace(/(.)\/$/, "$1");
  const [user, setUser] = useState<DemoUser>("user_finance");
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef(0);

  const open = useCallback((next: DemoUser) => {
    const request = ++latest.current;
    setUser(next);
    setSession(null); // unmounts the page at once, so nothing from the last role stays visible
    setError(null);
    Session.open(next).then(
      (opened) => request === latest.current && setSession(opened),
      (reason: Error) => request === latest.current && setError(reason.message),
    );
  }, []);

  useEffect(() => open("user_finance"), [open]);

  const tab = (href: string, label: string) => (
    <Link
      href={href}
      prefetch={false}
      aria-current={path === href ? "page" : undefined}
      className="border-b-2 border-transparent py-1 text-muted hover:text-ink aria-[current=page]:border-accent aria-[current=page]:text-ink"
    >
      {label}
    </Link>
  );

  return (
    <div className="flex min-h-dvh flex-col lg:h-dvh">
      <header className="flex flex-wrap items-center gap-x-8 gap-y-3 border-b border-line bg-surface px-4 py-3 sm:px-6">
        <span className="text-lg font-semibold tracking-tight">PermVault</span>
        <nav className="flex gap-5">
          {tab("/", "Workbench")}
          {tab("/pipeline", "3D view")}
          {/* The hosted demo has no evaluation results to show. */}
          {process.env.NEXT_PUBLIC_HOSTED_DEMO !== "1" && tab("/evaluation", "Evaluation")}
        </nav>
        <fieldset className="flex items-center gap-3 sm:ml-auto">
          <legend className="sr-only">Signed-in role</legend>
          <span aria-hidden className="text-sm text-muted">
            View as
          </span>
          <div className="flex overflow-hidden rounded-md border border-line">
            {USERS.map(({ id, label }) => (
              <button
                key={id}
                type="button"
                aria-pressed={user === id}
                onClick={() => user !== id && open(id)}
                className="border-l border-line px-3 py-1.5 text-sm first:border-l-0 hover:bg-paper aria-pressed:bg-accent aria-pressed:font-medium aria-pressed:text-accent-ink"
              >
                {label}
              </button>
            ))}
          </div>
        </fieldset>
      </header>
      {session ? (
        <SessionContext value={session}>
          <Fragment key={user}>{children}</Fragment>
        </SessionContext>
      ) : (
        <main className="grid flex-1 place-items-center p-6">
          {error ? (
            <div role="alert" className="max-w-md text-center">
              <p className="font-medium">Could not sign in</p>
              <p className="mt-1 text-muted">{error}</p>
              <button
                type="button"
                onClick={() => open(user)}
                className="mt-4 rounded-md bg-accent px-4 py-2 text-accent-ink"
              >
                Try again
              </button>
            </div>
          ) : (
            <p role="status" className="text-muted">
              Signing in…
            </p>
          )}
        </main>
      )}
    </div>
  );
}
