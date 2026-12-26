import assert from "node:assert/strict";
import { test } from "node:test";
import { parseSse, type SseMessage } from "./sse.ts";
import { parseTable } from "./table.ts";

async function parse(text: string, size: number): Promise<SseMessage[]> {
  const bytes = new TextEncoder().encode(text);
  async function* chunks() {
    for (let i = 0; i < bytes.length; i += size) yield bytes.slice(i, i + size);
  }
  return Array.fromAsync(parseSse(chunks()));
}

const STREAM = 'event: token\ndata: {"text":"₹42 "}\n\nevent: final\ndata: {}\n\n';

test("events survive any chunk size, including inside a character", async () => {
  for (const size of [1, 2, 3, 7, 1000]) {
    assert.deepEqual(await parse(STREAM, size), [
      { event: "token", data: '{"text":"₹42 "}' },
      { event: "final", data: "{}" },
    ]);
  }
});

test("an unfinished event is not delivered", async () => {
  assert.deepEqual(await parse('event: final\ndata: {"a"', 5), []);
});

test("a Markdown table is parsed", () => {
  assert.deepEqual(parseTable("| A | B |\n|---|---:|\n| 1 |  |"), {
    header: ["A", "B"],
    rows: [["1", ""]],
  });
});

test("ordinary text is not mistaken for a table", () => {
  assert.equal(parseTable("Revenue was | 42"), null);
  assert.equal(parseTable("| only one line |"), null);
  assert.equal(parseTable(""), null);
});
