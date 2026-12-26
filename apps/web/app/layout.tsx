import type { Metadata } from "next";
import type { ReactNode } from "react";
import { Shell } from "@/components/shell";
import "./globals.css";

export const metadata: Metadata = {
  title: "PermVault",
  description: "Search company documents and see only what your role allows.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans text-[15px] leading-normal antialiased">
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
