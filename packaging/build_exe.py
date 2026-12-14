"""One-command cross-platform builder for standalone DraftSage executable (`DraftSage.exe`).

Usage:
    python packaging/build_exe.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], cwd: Path) -> None:
    print(f"==> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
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

    exe_name = "DraftSage.exe" if sys.platform.startswith("win") else "DraftSage"
    out = ROOT / "dist" / exe_name
    print(f"\nBuilt standalone executable: {out} ({out.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
