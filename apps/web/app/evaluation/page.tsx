import type { Metadata } from "next";
import { Evaluation } from "@/components/evaluation";

export const metadata: Metadata = { title: "Evaluation · PermVault" };

export default function Page() {
  return <Evaluation />;
}
