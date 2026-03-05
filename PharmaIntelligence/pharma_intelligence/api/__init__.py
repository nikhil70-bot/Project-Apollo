"""
pharma_intelligence.api
-----------------------
FastAPI application layer.

Exposes the reasoning engine and index over HTTP so the research UI
can call /ask and /documents without importing Python directly.
"""

from .app import create_app

__all__ = ["create_app"]
