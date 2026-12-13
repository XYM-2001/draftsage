"""Command-line entrypoint for running DraftSage."""

from __future__ import annotations

import argparse
import uvicorn

from draftsage.config import load_config


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="DraftSage — Riot-compliant AI LoL Draft Assistant")
    parser.add_argument("--host", default=cfg.host, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=cfg.port, help="Bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Enable hot reload for development")
    args = parser.parse_args(argv)

    uvicorn.run(
        "draftsage.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
