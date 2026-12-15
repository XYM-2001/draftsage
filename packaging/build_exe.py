"""Cross-platform builder for the native GUI DraftSage Desktop App.

Usage:
    python packaging/build_exe.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "packaging" / "assets"


def run(cmd: list[str], cwd: Path) -> None:
    print(f"==> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _ensure_icons() -> None:
    if not (ASSETS_DIR / "draftsage.ico").is_file() or not (ASSETS_DIR / "draftsage.png").is_file():
        run([sys.executable, str(ROOT / "packaging" / "generate_icons.py")], cwd=ROOT)

    # On macOS, generate native .icns iconset from draftsage.png using built-in sips + iconutil
    icns_path = ASSETS_DIR / "draftsage.icns"
    if sys.platform == "darwin" and not icns_path.is_file() and shutil.which("sips") and shutil.which("iconutil"):
        src_png = ASSETS_DIR / "draftsage.png"
        with tempfile.TemporaryDirectory() as tmp:
            iconset = Path(tmp) / "draftsage.iconset"
            iconset.mkdir()
            for size in (16, 32, 64, 128, 256, 512):
                out_1x = iconset / f"icon_{size}x{size}.png"
                subprocess.run(
                    ["sips", "-z", str(size), str(size), str(src_png), "--out", str(out_1x)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                if size <= 256:
                    out_2x = iconset / f"icon_{size}x{size}@2x.png"
                    subprocess.run(
                        ["sips", "-z", str(size * 2), str(size * 2), str(src_png), "--out", str(out_2x)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
            subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)
            print(f"Generated macOS app icon: {icns_path}")


def main() -> None:
    _ensure_icons()

    frontend_dist = ROOT / "frontend" / "dist" / "index.html"
    if not frontend_dist.is_file():
        npm = shutil.which("npm")
        if not npm:
            raise SystemExit("npm not found. Install Node.js 20+ to build frontend/dist first.")
        run([npm, "install"], cwd=ROOT / "frontend")
        run([npm, "run", "build"], cwd=ROOT / "frontend")

    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(ROOT / "dist"),
            "--workpath",
            str(ROOT / "build" / "pyinstaller"),
            str(ROOT / "packaging" / "draftsage.spec"),
        ],
        cwd=ROOT,
    )

    if sys.platform == "darwin":
        out = ROOT / "dist" / "DraftSage.app"
        print(f"\nBuilt macOS native desktop app bundle: {out}")
    else:
        exe_name = "DraftSage.exe" if sys.platform.startswith("win") else "DraftSage"
        out = ROOT / "dist" / "DraftSage" / exe_name
        print(f"\nBuilt native desktop app: {out}")


if __name__ == "__main__":
    main()
