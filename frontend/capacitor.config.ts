import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "dev.logsim.pilot",
  appName: "logsim",
  webDir: "dist",
  server: {
    // The app is served from https://localhost inside the WebView, so http servers are blocked as mixed content.
    androidScheme: "https",
    iosScheme: "https",
    cleartext: false,
  },
  android: {
    allowMixedContent: false,
    webContentsDebuggingEnabled: false,
  },
  plugins: {
    SplashScreen: { launchAutoHide: false, backgroundColor: "#0f172a", showSpinner: false },
  },
};

export default config;
