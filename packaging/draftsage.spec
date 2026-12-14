# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for building standalone single-file DraftSage executables.

Builds:
  - Windows: dist/DraftSage.exe
  - macOS / Linux: dist/DraftSage

Bundles the compiled React War-Room UI (`frontend/dist`), required compliance
manifests (`README.md`, `RIOT_COMPLIANCE.md`, `.gitignore`), and template files
so the executable runs with zero Python, Node.js, or virtual environment setup.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
ICON_PATH = ROOT / "packaging" / "draftsage.ico"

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

for pkg in ("certifi", "pydantic", "google.genai"):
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
]

for mod in ("draftsage", "uvicorn", "fastapi", "starlette", "pydantic", "google.genai"):
    try:
        hiddenimports += collect_submodules(
            mod,
            filter=lambda name: ".tests" not in name and not name.endswith(".test"),
        )
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "backend")],
    binaries=[],
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "numpy", "scipy", "pandas", "PIL"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="DraftSage",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
)
