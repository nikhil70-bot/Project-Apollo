"""
run_server.py
-------------
Start the PharmaIntelligence research platform API server.

Usage
-----
    python run_server.py [--host HOST] [--port PORT] [--model MODEL] [--no-browser]

Defaults
--------
    host    : 127.0.0.1
    port    : 8000
    model   : mistral
    browser : opened automatically

The server mounts the FastAPI application and serves the UI from ui/.
Navigate to http://127.0.0.1:8000 once the server is ready.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so pharma_intelligence is importable
# when running directly (python run_server.py) rather than as a package.
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("run_server")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PharmaIntelligence Research Platform",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",       default="127.0.0.1",   help="Bind host")
    parser.add_argument("--port",       default=8000, type=int, help="Bind port")
    parser.add_argument("--model",      default="mistral",      help="Ollama model name")
    parser.add_argument("--no-browser", action="store_true",    help="Do not open browser")
    parser.add_argument("--reload",     action="store_true",    help="Enable uvicorn hot-reload (dev only)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Browser opener
# ---------------------------------------------------------------------------

def _open_browser(url: str, delay: float = 1.5) -> None:
    """Open the browser after a short delay to let the server start."""
    def _open() -> None:
        time.sleep(delay)
        logger.info("Opening browser: %s", url)
        webbrowser.open(url)

    t = threading.Thread(target=_open, daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # Import here (after sys.path is set) so model_name can be forwarded.
    from pharma_intelligence.api.app import create_app

    logger.info("Building application (model=%s)…", args.model)
    app = create_app(model_name=args.model)

    url = f"http://{args.host}:{args.port}"
    logger.info("Starting server at %s", url)
    logger.info("Research UI → %s/ui/index.html", url)
    logger.info("API docs    → %s/api/docs", url)

    if not args.no_browser:
        _open_browser(f"{url}/ui/index.html")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",   # suppress uvicorn access logs; app uses its own
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
