# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for building the native GUI DraftSage Desktop App.

Builds (fast-start onedir bundle with zero terminal window on Windows/macOS):
  - Windows: dist/DraftSage/DraftSage.exe (+ Inno Setup DraftSage-Setup-windows-x64.exe)
  - macOS:   dist/DraftSage.app (+ DraftSage-macos-arm64.dmg)
  - Linux:   dist/DraftSage/DraftSage (+ DraftSage-linux-x64.tar.gz)

Bundles the compiled React War-Room UI (`frontend/dist`), custom hextech app icons,
native OS WebView bindings (`pywebview`), and Riot compliance manifests.
"""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
ASSETS_DIR = ROOT / "packaging" / "assets"
ICO_PATH = ASSETS_DIR / "draftsage.ico"
ICNS_PATH = ASSETS_DIR / "draftsage.icns"
PNG_PATH = ASSETS_DIR / "draftsage.png"

if not (FRONTEND_DIST / "index.html").is_file():
    raise SystemExit(
        f"Missing compiled frontend at {FRONTEND_DIST}. Run `cd frontend && npm install && npm run build` first."
    )

datas = [
    (str(FRONTEND_DIST), "frontend/dist"),
    (str(ROOT / "README.md"), "."),
    (str(ROOT / "RIOT_COMPLIANCE.md"), "."),
    (str(ROOT / ".gitignore"), "."),
    (str(ROOT / ".env.example"), "."),
    (str(ROOT / "config.example.yaml"), "."),
]

if PNG_PATH.is_file():
    datas.append((str(PNG_PATH), "packaging/assets"))
if ICO_PATH.is_file():
    datas.append((str(ICO_PATH), "packaging/assets"))

for pkg in ("certifi", "pydantic", "google.genai", "webview", "clr_loader", "pythonnet"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "websockets",
    "httpx",
    "httpcore",
    "h11",
    "anyio",
    "anyio._backends._asyncio",
    "dotenv",
    "yaml",
    "sqlite3",
    "webview",
    "proxy_tools",
    "bottle",
]

collect_mods = ["draftsage", "uvicorn", "fastapi", "starlette", "pydantic", "google.genai", "webview"]
if sys.platform.startswith("win"):
    collect_mods += ["clr_loader", "pythonnet"]

if sys.platform.startswith("win"):
    _webview_excluded_prefixes = (
        "webview.platforms.cocoa",
        "webview.platforms.gtk",
        "webview.platforms.qt",
        "webview.platforms.android",
        "webview.platforms.cef",
    )
elif sys.platform == "darwin":
    _webview_excluded_prefixes = (
        "webview.platforms.winforms",
        "webview.platforms.edgechromium",
        "webview.platforms.mshtml",
        "webview.platforms.gtk",
        "webview.platforms.qt",
        "webview.platforms.android",
        "webview.platforms.cef",
    )
else:
    _webview_excluded_prefixes = (
        "webview.platforms.winforms",
        "webview.platforms.edgechromium",
        "webview.platforms.mshtml",
        "webview.platforms.cocoa",
        "webview.platforms.android",
        "webview.platforms.cef",
    )

for mod in collect_mods:
    try:
        hiddenimports += collect_submodules(
            mod,
            filter=lambda name: (
                ".tests" not in name
                and not name.endswith(".test")
                and not (mod == "webview" and name.startswith(_webview_excluded_prefixes))
            ),
        )
    except Exception:
        pass

# Windowed (zero terminal) on Windows & macOS; keep standard binary on Linux headless compatibility
use_console = not (sys.platform.startswith("win") or sys.platform == "darwin")
if os.getenv("DRAFTSAGE_CONSOLE", "").lower() in {"1", "true"}:
    use_console = True

app_icon = None
if sys.platform.startswith("win") and ICO_PATH.is_file():
    app_icon = str(ICO_PATH)
elif sys.platform == "darwin" and ICNS_PATH.is_file():
    app_icon = str(ICNS_PATH)
elif PNG_PATH.is_file():
    app_icon = str(PNG_PATH)

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "backend")],
    binaries=[],
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "numpy",
        "scipy",
        "pandas",
        "PIL",
        "pytest",
        "_pytest",
        "pydoc",
        "doctest",
        "IPython",
        "jupyter",
        "unittest",
        "test",
        "idlelib",
        "turtle",
        "turtledemo",
        "lib2to3",
        "setuptools",
        "pip",
        "wheel",
        "ensurepip",
        "distutils",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DraftSage",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=use_console,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=os.getenv("APPLE_CODESIGN_IDENTITY") or None,
    entitlements_file=None,
    icon=app_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DraftSage",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="DraftSage.app",
        icon=str(ICNS_PATH) if ICNS_PATH.is_file() else None,
        bundle_identifier="com.draftsage.app",
        info_plist={
            "CFBundleName": "DraftSage",
            "CFBundleDisplayName": "DraftSage",
            "CFBundleShortVersionString": "0.5.4",
            "CFBundleVersion": "0.5.4",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        },
    )
