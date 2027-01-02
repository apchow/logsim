# logsim app (web PWA, Android, iPhone)

One React + TypeScript codebase for the web (installable PWA, deployed on Vercel) and, through Capacitor, the
Android and iPhone apps. The app never computes a KPI, an interval or a recommendation itself: it shows the
numbers in `pilot_report.json` as the engine wrote them.

**Live:** <https://logsim-mu.vercel.app> (deployed from `main`; see [Deploy on Vercel](#deploy-on-vercel)).

## Modes

- **DEMO**: opens the committed example report (`examples/byod_template/example_report`), bundled into the app.
  Works offline on first launch and sends nothing anywhere.
- **LIVE**: you enter your own logsim server. The app uploads your bundle zip, starts `evaluate`, shows progress,
  then the dashboard and the full report. The server must be `https://`; `http://` is accepted only for
  `localhost` / `127.0.0.1` while you test. Nothing is uploaded until you pick LIVE and enter a server.
- Every run includes the baseline policy (`current_replay`, or `history_replay` when the bundle has a
  `dispatch_log`), because each result is a comparison against it. The app and the server both add it.

## Run it

```bash
# API (from the repo root). List the app's origin so the browser may call the API.
LOGSIM_CORS_ORIGINS=http://localhost:5173 uv run uvicorn app.api.main:app --port 8000

# App
cd frontend
npm ci
npm run dev        # http://localhost:5173, then LIVE -> http://localhost:8000
```

`npm run build` writes `dist/`; `npm run preview` serves it on port 4173.

## Tests

```bash
npm run typecheck
npm test                 # Vitest: report schema, dashboard numbers, server address rules, storage, API client
npm run e2e              # Playwright: starts uvicorn + the built app; LIVE run of the example, seeds 1-5,
                         # must reproduce config_hash, results_sha256 and dataset_sha256 of the committed report
npm run audit            # npm audit, runtime packages, high and critical
```

`src/data/` holds copies of `examples/byod_template/{example,example_report,blank}`. After changing those, run
`npm run sync-example`; a unit test fails in CI when the copies drift.

## Security

- **No secrets in the client.** The app ships no API keys and has no backend of its own. If your server sets `LOGSIM_API_KEY`, you type the key on the server screen; the app sends it as `X-API-Key` and keeps it in memory only, never in device storage.
- **Transport:** LIVE servers must be https (except localhost). Requests send no cookies and no referrer, and
  refuse redirects. The service worker caches the app shell only, never API responses.
- **Untrusted input:** every server response and every stored report is validated with a schema before use.
  The report's Markdown is rendered without raw HTML, and links are kept only when they are `https://`.
- **Headers:** `vercel.json` sets a strict Content-Security-Policy (scripts from the app's own origin only; no
  inline scripts, no `eval`), HSTS, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer` and a
  Permissions-Policy that turns off camera, microphone, location and payments. `index.html` carries the same
  CSP for the mobile shells.
- **Server side** (see `docs/api.md`): uploads are capped at 10 MB zipped, 60 MB unpacked and 32 entries;
  only known table file names are accepted, with no paths, symlinks or encrypted entries; ids are random and
  checked before use; a run takes 2 to 20 seeds, one run works at a time and at most 4 wait (the rest get
  429); the newest 32 uploads and 32 reports are kept, and an upload a waiting run still needs is never
  pruned. CORS is off unless `LOGSIM_CORS_ORIGINS` lists the app's origin, for example
  `LOGSIM_CORS_ORIGINS=https://logsim-mu.vercel.app`.
- **On device:** the server address and the last 10 reports, in local storage. History → "Clear everything"
  removes them.

## Get the phone builds

1. Open the [`app` workflow runs](https://github.com/apchow/logsim/actions/workflows/app.yml?query=branch%3Amain)
   and pick the newest green run on `main` (you need to be signed in to GitHub to download artifacts).
2. Under **Artifacts**, download `logsim-android-debug-apk` or `logsim-ios-unsigned-ipa`. Artifacts are kept
   for 30 days; any later push to `main` makes new ones.
3. Unzip it and check the file against `SHA256SUMS` (`sha256sum -c SHA256SUMS`, or
   `shasum -a 256 -c SHA256SUMS` on a Mac).

## Android (unofficial debug APK)

Not for the Play Store: the APK is signed with a debug key, so it installs by hand only
("install unknown apps" must be allowed for the app you open it from). Each CI run uploads it as the
`logsim-android-debug-apk` artifact with its SHA-256. CI keeps one debug signing key across runs, so a newer
APK installs over an older one and keeps your saved servers and history. (APKs built before this change were
signed with a one-off key: uninstall that one once before installing a newer APK.)

To build it yourself you need Node 24, Java 21 and the Android SDK:

```bash
npm ci
npm run android:apk      # builds the web app, copies it into android/, runs ./gradlew assembleDebug
# -> android/app/build/outputs/apk/debug/app-debug.apk
```

Inside the app: LIVE servers must be https (no exception for localhost, because the phone has no logsim
server of its own), no clear-text traffic and no user-added certificate authorities, no cloud backup of
saved servers and reports, exports go through the share sheet from the app's cache folder only, and the
only permission is internet access. PDF export is web only.

## iPhone (unofficial unsigned IPA)

Not for the App Store or TestFlight. CI builds the app on macOS without code signing and uploads
`logsim-ios-unsigned-ipa` with its SHA-256. An unsigned IPA does not install on an iPhone as is: it has to be
re-signed with your own Apple certificate and provisioning profile first (for example with Xcode and a free
or paid Apple developer account, or a re-signing tool).

To build it yourself on a Mac with Xcode and Node 24: `npm ci && npm run ios:sync`, then open
`ios/App/App.xcodeproj`, pick your team and run it on your phone.

The same rules as Android apply: https-only LIVE servers (App Transport Security stays on), settings and
history in the app's own storage, exports through the share sheet, PDF export web only.

## Deploy on Vercel

The hosted app at <https://logsim-mu.vercel.app> is a Vercel project linked to this repository with
**Root Directory** `frontend` (framework: Vite). Every push to `main` deploys production, and every pull
request gets its own preview link in a Vercel comment. The build command (`npm ci`, `npm run build`), the
`dist/` output and the security headers come from `frontend/vercel.json`.

To host your own copy, create a Vercel project from your fork with the same Root Directory, then start your
API with `LOGSIM_CORS_ORIGINS=https://<your-project>.vercel.app`. The web app is static: it holds no secrets
and needs no environment variables.

## License

AGPL-3.0-or-later, or the commercial license in `COMMERCIAL-LICENSE.md`, like the rest of logsim.
