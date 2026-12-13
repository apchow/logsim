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

/** A safe file name stem: letters, digits, dash and underscore only. */
export function safeName(s: string): string {
  return s.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60) || "report";
}
