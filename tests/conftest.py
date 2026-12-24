"""Shared pytest configuration."""

from __future__ import annotations

import os

# Ensure GROQ_API_KEY is always set for tests (never hits real API)
os.environ.setdefault("GROQ_API_KEY", "test_key_for_pytest")
