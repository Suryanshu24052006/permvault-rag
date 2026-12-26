export interface ParsedTable {
  header: string[];
  rows: string[][];
}

const cells = (line: string) =>
  line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());

/** Reads the Markdown table Docling writes for a table chunk. Returns null for anything else. */
export function parseTable(markdown: string): ParsedTable | null {
  const lines = markdown.trim().split("\n");
  const [head, divider, ...body] = lines;
  if (!head?.startsWith("|") || !divider || !/^\|[\s:|-]+\|$/.test(divider.trim())) return null;
  return { header: cells(head), rows: body.map(cells) };
}
