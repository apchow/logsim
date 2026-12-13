import { unzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { exampleBundleZip } from "../src/lib/example";
import { blobToBase64, isTextBlob } from "../src/lib/files";

describe("native file export", () => {
  it("treats JSON and Markdown as text and ZIPs as binary", () => {
    expect(isTextBlob(new Blob(["{}"], { type: "application/json" }))).toBe(true);
    expect(isTextBlob(new Blob(["# r"], { type: "text/markdown" }))).toBe(true);
    expect(isTextBlob(exampleBundleZip())).toBe(false);
  });

  it("keeps a ZIP's exact bytes through base64, so it still unzips", async () => {
    const zip = exampleBundleZip();
    const original = new Uint8Array(await zip.arrayBuffer());
    const roundTrip = Uint8Array.from(atob(await blobToBase64(zip)), (c) => c.charCodeAt(0));
    expect(roundTrip).toEqual(original);
    expect(Object.keys(unzipSync(roundTrip)).length).toBeGreaterThan(3);
  });

  it("handles files larger than one chunk", async () => {
    const big = new Uint8Array(100_000).map((_, i) => (i * 31) % 256);
    const back = Uint8Array.from(atob(await blobToBase64(new Blob([big]))), (c) => c.charCodeAt(0));
    expect(back).toEqual(big);
  });
});
