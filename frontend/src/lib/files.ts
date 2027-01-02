// Saving and sharing files. The web uses a download link; the Android and iPhone shells swap in the
// native share sheet through setFileSaver().
export type FileSaver = (name: string, blob: Blob) => Promise<void>;

export const browserSaver: FileSaver = async (name, blob) => {
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }
};

let saver: FileSaver = browserSaver;
export function setFileSaver(s: FileSaver): void {
  saver = s;
}
export function saveFile(name: string, blob: Blob): Promise<void> {
  return saver(name, blob);
}

/** True for text the share sheet can take as UTF-8 (JSON, Markdown, CSV); false for ZIPs and other binaries. */
export function isTextBlob(blob: Blob): boolean {
  const t = blob.type.split(";")[0]?.trim().toLowerCase() ?? "";
  return t.startsWith("text/") || t === "application/json";
}

/** Base64 of the blob's exact bytes, for writing binary files on the phone without changing them. */
export async function blobToBase64(blob: Blob): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** A safe file name stem: letters, digits, dash and underscore only. */
export function safeName(s: string): string {
  return s.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60) || "report";
}
