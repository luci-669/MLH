"""Thin re-export so existing `src.api:app` entry points keep working."""

from mlh.api import app

__all__ = ["app"]
