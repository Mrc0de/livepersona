"""Run the Conductor:  python -m conductor   (configuration via LIVEPERSONA_* environment variables)."""

from __future__ import annotations

import logging

import uvicorn

from .app import create_app
from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        ws_ping_interval=5.0,  # keeps the RunPod proxy from idling the socket out
        ws_ping_timeout=20.0,
        ws_max_size=8 * 1024 * 1024,
        log_level=settings.log_level.lower(),
        proxy_headers=True,
    )


if __name__ == "__main__":
    main()
