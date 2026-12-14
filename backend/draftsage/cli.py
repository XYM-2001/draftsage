"""Command-line & standalone executable entrypoint for DraftSage."""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import webbrowser

import uvicorn

from draftsage import APP_NAME, __version__
from draftsage.config import app_storage_dir, is_frozen, load_config


def _open_browser_when_ready(host: str, port: int, timeout_seconds: float = 15.0) -> None:
    """Wait until the local server accepts connections, then open the War-Room UI."""
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{connect_host}:{port}"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, port), timeout=0.4):
                break
        except OSError:
            time.sleep(0.25)
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="DraftSage — Riot-compliant AI LoL Ban & Pick Draft Assistant"
    )
    parser.add_argument("--host", default=cfg.host, help=f"Bind host (default: {cfg.host})")
    parser.add_argument("--port", type=int, default=cfg.port, help=f"Bind port (default: {cfg.port})")
    parser.add_argument("--reload", action="store_true", help="Enable hot reload for development")
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        default=None,
        help="Automatically open the DraftSage UI in your default browser (default behavior).",
    )
    parser.add_argument(
        "--no-open",
        dest="open_browser",
        action="store_false",
        help="Do not automatically launch a browser window.",
    )
    args = parser.parse_args(argv)

    env_no_open = os.getenv("DRAFTSAGE_NO_OPEN", "").lower() in {"1", "true", "yes"} or bool(
        os.getenv("CI")
    )
    should_open = (not env_no_open) if args.open_browser is None else args.open_browser

    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::", ""} else args.host
    url = f"http://{display_host}:{args.port}"
    storage = app_storage_dir()
    print(f"\n  ============================================================")
    print(f"   {APP_NAME} v{__version__} — AI League of Legends Ban & Pick Advisor")
    print(f"  ============================================================")
    print(f"   War-Room UI : {url}")
    print(f"   Local Data  : {storage}")
    print("   Stop App    : Close this window or press Ctrl+C")
    print("  ============================================================\n", flush=True)

    if should_open:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, args.port),
            daemon=True,
        ).start()

    if args.reload and not is_frozen():
        uvicorn.run(
            "draftsage.api.app:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        # Import the FastAPI app object directly so PyInstaller frozen binaries work reliably
        from draftsage.api.app import app as fastapi_app

        uvicorn.run(
            fastapi_app,
            host=args.host,
            port=args.port,
            reload=False,
        )


if __name__ == "__main__":
    main()
