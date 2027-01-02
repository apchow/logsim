// LIVE mode talks only to a server the user typed in. It must be https, except a server on this device
// (localhost / 127.0.0.1 / [::1]), so bundles and reports never cross a network in clear text.

export class ServerUrlError extends Error {}

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

// The Android and iPhone apps run from a secure origin and have no server of their own on the phone,
// so they turn local http off and accept https only.
let allowLocalHttp = true;
export function setAllowLocalHttp(allow: boolean): void {
  allowLocalHttp = allow;
}

export function normalizeServerUrl(input: string): string {
  const raw = input.trim();
  if (!raw) throw new ServerUrlError("Enter your logsim server's address.");
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new ServerUrlError("That isn't a full address. It should start with https://");
  }
  if (url.username || url.password) throw new ServerUrlError("Leave user names and passwords out of the address.");
  if (url.search || url.hash) throw new ServerUrlError("Leave ? and # parts out of the address.");
  const local = allowLocalHttp && LOCAL_HOSTS.has(url.hostname);
  if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) {
    throw new ServerUrlError(
      allowLocalHttp
        ? "The server must use https://. Plain http:// is only allowed for localhost."
        : "The server must use https://.",
    );
  }
  return url.toString().replace(/\/+$/, "");
}
