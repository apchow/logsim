// Copies the repo's example bundle, example report and blank template into src/data/ so the app can ship
// them offline (DEMO mode, "Use the example", Templates). Run after changing anything in examples/.
// tests/example-sync.test.ts fails in CI when the copies drift from examples/.
import { copyFileSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const out = join(here, "..", "src", "data");
const pairs = [
  ["examples/byod_template/example", "example_bundle"],
  ["examples/byod_template/example_report", "example_report"],
  ["examples/byod_template/blank", "blank_template"],
];
for (const [from, to] of pairs) {
  const dest = join(out, to);
  rmSync(dest, { recursive: true, force: true });
  mkdirSync(dest, { recursive: true });
  for (const name of readdirSync(join(repo, from))) {
    copyFileSync(join(repo, from, name), join(dest, name));
  }
}
console.log("synced example data into src/data/");
