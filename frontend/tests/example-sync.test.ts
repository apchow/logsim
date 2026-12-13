import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

// The app ships copies of examples/ (scripts/sync-example.mjs). They must be byte-identical.
const repo = join(__dirname, "../..");
const pairs: [string, string][] = [
  ["examples/byod_template/example", "frontend/src/data/example_bundle"],
  ["examples/byod_template/example_report", "frontend/src/data/example_report"],
  ["examples/byod_template/blank", "frontend/src/data/blank_template"],
];

describe("shipped example data", () => {
  it.each(pairs)("%s matches %s (run npm run sync-example if not)", (from, to) => {
    const a = readdirSync(join(repo, from)).sort();
    const b = readdirSync(join(repo, to)).sort();
    expect(b).toEqual(a);
    for (const name of a) {
      expect(readFileSync(join(repo, to, name)).equals(readFileSync(join(repo, from, name)))).toBe(true);
    }
  });
});
