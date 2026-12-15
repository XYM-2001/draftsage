# Desktop App Packaging, Signing & Zero-Warning Distribution Guide

> [Overview](../README.md) · [Architecture](./ARCHITECTURE.md) · [Features & UX](./FEATURES.md) · [Riot Compliance](../RIOT_COMPLIANCE.md) · **Distribution & Signing**

Starting in **`v0.3.0`**, **DraftSage** ships as a **true native lightweight desktop app** — with **zero terminal window**, a custom hextech app icon, single-instance window focus, OS-native **Microsoft Edge WebView2** (Windows) / **WKWebView** (macOS) for minimal RAM/CPU usage (~45–60 MB total vs. 300+ MB Electron), and a zero-admin **Windows Setup Installer** (`DraftSage-Setup-windows-x64.exe`).

---

## Why Does Windows or macOS Show a One-Time Security Warning on Unsigned Downloads?

When anyone downloads an installer directly from GitHub Releases, **Windows Defender SmartScreen** (*"Windows protected your PC"*) and **macOS Gatekeeper** (*"cannot be opened because the developer cannot be verified"*) check whether the binary carries a **trusted digital code-signing certificate**.

No unsigned executable can bypass SmartScreen or Gatekeeper. Below are the **two official, sanctioned ways** to eliminate that prompt permanently for all users:

---

## Option 1 (Recommended & Lowest Cost for Windows): Publish to Microsoft Store (MSIX)

When you submit a packaged MSIX to the **Microsoft Store**, **Microsoft digitally signs your app automatically with Microsoft's root certificate** — so every Windows 10/11 user can install DraftSage in 1 click from the Store with **zero SmartScreen prompt** and **automatic background updates**.

- **Cost:** One-time ~\$19 individual Microsoft Partner Center registration (no annual certificate renewal).
- **Ready-to-use manifest included:** `packaging/windows/AppxManifest.xml`.

### Build an MSIX Package Locally (Windows)

1. Build the native app bundle:
   ```powershell
   python packaging/build_exe.py
   ```
2. Assemble the MSIX staging folder:
   ```powershell
   mkdir msix_stage\Assets
   copy packaging\windows\AppxManifest.xml msix_stage\
   copy packaging\assets\draftsage.png msix_stage\Assets\
   copy packaging\assets\draftsage-256.png msix_stage\Assets\
   xcopy /E /I dist\DraftSage msix_stage\DraftSage
   ```
3. Replace `Publisher="CN=..."` in `msix_stage\AppxManifest.xml` with your Partner Center Publisher ID, then pack with the Windows SDK `makeappx.exe`:
   ```powershell
   makeappx pack /d msix_stage /p DraftSage-windows-x64.msix
   ```
4. Upload `DraftSage-windows-x64.msix` in [Microsoft Partner Center](https://partner.microsoft.com/dashboard) — Microsoft signs and distributes it directly to the Microsoft Store.

---

## Option 2: Automated Code Signing in GitHub Actions (Direct GitHub Releases)

`.github/workflows/release.yml` already includes automatic **Windows Authenticode signing** and **macOS signing + notarization** hooks. Simply add the repository secrets below in **GitHub → Settings → Secrets and variables → Actions** and tag a new release (`v0.3.x`):

### Windows Code Signing Secrets (Authenticode / EV / Trusted Signing PFX)

| GitHub Secret | Purpose |
| :--- | :--- |
| `WINDOWS_CERT_PFX_BASE64` | Base64-encoded `.pfx` code-signing certificate (from DigiCert, Sectigo, Certum, SSL.com, or Azure Key Vault). |
| `WINDOWS_CERT_PASSWORD` | Password protecting the `.pfx` certificate. |

When present, the release workflow automatically runs `signtool.exe sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256` on **both** `DraftSage.exe` and `DraftSage-Setup-windows-x64.exe`.

### macOS Signing & Notarization Secrets (Apple Developer ID)

| GitHub Secret | Purpose |
| :--- | :--- |
| `APPLE_CERTIFICATE_BASE64` | Base64-encoded `.p12` *Developer ID Application* certificate. |
| `APPLE_CERTIFICATE_PASSWORD` | Password for the `.p12` certificate. |
| `APPLE_CODESIGN_IDENTITY` | Full identity string (e.g., `Developer ID Application: Your Name (TEAMID)`). |
| `APPLE_ID` | Apple ID email for `xcrun notarytool`. |
| `APPLE_APP_PASSWORD` | App-specific password generated at appleid.apple.com. |
| `APPLE_TEAM_ID` | 10-character Apple Developer Team ID. |

---

## System Resource Optimization Architecture

DraftSage is engineered to keep CPU and RAM impact negligible during live League of Legends matches:

- **OS-Native WebView2 (No Embedded Chromium):** Uses Windows' pre-installed Microsoft Edge WebView2 instead of shipping a second 300 MB browser process.
- **Adaptive LCU Polling:** Polls at `350ms` during active `ChampSelect` for instant pick-order swap & ARAM bench detection, then automatically backs off to **`6.0s` during `InProgress` matches** (~0.0% CPU, zero FPS impact) and **`3.0s–6.0s` when idle/offline** (with zero repeated PowerShell spawns).
- **Persistent Pooled HTTP + Bounded Caches:** Reuses bounded `httpx.AsyncClient` connection pools, caps in-memory OP.GG lookup caches at 96 entries, and configures SQLite WAL mode with a `2 MB` cache limit and startup expired-entry pruning.
- **Zero-Idle-CPU UI:** Countdown timer ticks only when an active turn is visible (paused when alt-tabbed into fullscreen League), WebSocket keep-alive runs every `45s`, and sticky header blur compositing is removed.
