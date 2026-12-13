import { Capacitor } from "@capacitor/core";
import { blobToBase64, isTextBlob, setFileSaver } from "./lib/files";
import { setAllowLocalHttp } from "./lib/server";
import { setStore } from "./lib/storage";

/** True inside the Android or iPhone app, false on the web. */
export const isNative = Capacitor.isNativePlatform();

// On the web nothing changes. Inside the Android and iPhone apps: settings and history go to the
// app's private preferences, exports go through the system share sheet, and LIVE servers must be https.
// The native plugins are loaded only there, so the web bundle does not carry them.
export async function setupPlatform(): Promise<void> {
  if (!isNative) return;
  setAllowLocalHttp(false);

  const [{ Preferences }, { Filesystem, Directory, Encoding }, { Share }, { SplashScreen }] = await Promise.all([
    import("@capacitor/preferences"),
    import("@capacitor/filesystem"),
    import("@capacitor/share"),
    import("@capacitor/splash-screen"),
  ]);

  setStore({
    async get(key) {
      return (await Preferences.get({ key })).value;
    },
    async set(key, value) {
      await Preferences.set({ key, value });
    },
    async remove(key) {
      await Preferences.remove({ key });
    },
  });

  setFileSaver(async (name, blob) => {
    // Written to the app's cache folder only, then handed to the share sheet; the user picks where it goes.
    // JSON and Markdown are written as UTF-8 text; ZIPs and other binaries as their exact bytes (base64 in,
    // no text encoding), so a shared template or bundle still unzips.
    const written = isTextBlob(blob)
      ? await Filesystem.writeFile({ path: name, data: await blob.text(), directory: Directory.Cache, encoding: Encoding.UTF8 })
      : await Filesystem.writeFile({ path: name, data: await blobToBase64(blob), directory: Directory.Cache });
    await Share.share({ title: name, files: [written.uri] });
  });

  await SplashScreen.hide();
}
