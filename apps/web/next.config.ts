import path from "node:path";
import type { NextConfig } from "next";

const api = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const dev = process.env.NODE_ENV === "development";

// Pages come from the API as blobs, so no outside image host is ever needed. This also stops an
// answer from loading a remote image that could carry data out.
const csp = [
  "default-src 'self'",
  `connect-src 'self' ${api}${dev ? " ws:" : ""}`,
  "img-src 'self' blob: data:",
  `script-src 'self' 'unsafe-inline'${dev ? " 'unsafe-eval'" : ""}`,
  "style-src 'self' 'unsafe-inline'",
  "frame-ancestors 'none'",
  "base-uri 'self'",
  "form-action 'self'",
].join("; ");

// WEB_EXPORT builds plain files for the hosted demo, where deploy/hosted.py sets these headers.
const exported = process.env.WEB_EXPORT === "1";

const config: NextConfig = {
  output: exported ? "export" : "standalone",
  trailingSlash: exported,
  outputFileTracingRoot: path.join(import.meta.dirname, "../.."),
  poweredByHeader: false,
  headers: exported ? undefined : async () => [
    {
      source: "/:path*",
      headers: [
        { key: "Content-Security-Policy", value: csp },
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "Referrer-Policy", value: "no-referrer" },
      ],
    },
  ],
};

export default config;
