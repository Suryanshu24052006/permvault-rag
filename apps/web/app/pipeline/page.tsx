import type { Metadata } from "next";
import { Pipeline } from "@/components/pipeline";

export const metadata: Metadata = { title: "3D view · PermVault" };

export default function Page() {
  return <Pipeline />;
}
