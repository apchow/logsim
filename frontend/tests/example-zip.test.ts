import { unzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { exampleBundleZip, exampleReport } from "../src/lib/example";

describe("offline example", () => {
  it("ships the example report for DEMO mode", () => {
    expect(exampleReport.n_runs).toBeGreaterThan(0);
  });
  it("zips exactly the example bundle files, flat", async () => {
    const files = Object.keys(unzipSync(new Uint8Array(await exampleBundleZip().arrayBuffer()))).sort();
    expect(files).toEqual(["bundle.json", "locations.csv", "orders.csv", "skus.csv", "vehicles.csv"]);
  });
});
