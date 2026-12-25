"""Multi-tenant configuration loader and guardrail enforcement.

Tenant configs live in ``tenants/<id>.json``.  The ``example`` tenant
(``tenants/example.json``) is the template and is committed to the repo.
All other tenant files are gitignored for data-privacy reasons.

Usage
-----
    from tenant import get_tenant, check_daily_limit, record_usage

    cfg = get_tenant("skyline")          # loads tenants/skyline.json
    check_daily_limit(cfg)               # raises TenantLimitExceeded if over
    record_usage(cfg.id, stt_ms=400, llm_ms=300, tts_ms=200,
                 tokens_in=120, tokens_out=45)

Single-tenant backward-compat
------------------------------
When ``tenant_id`` is ``None`` or ``"default"``, the system falls back to
``business.json`` exactly as before — no tenant file required.

Schema: ``tenants/<id>.json``
-----------------------------
{
  "id":               "skyline",
  "name":             "Skyline Calisthenics",
  "default_language": "en",
  "languages":        ["en", "hi", "mr"],
  "voice_map":        {"en": "en_US-lessac-medium", ...},
  "greeting":         "Hello, thank you for calling Skyline Calisthenics.",
  "fallback_message": "I'm having trouble right now. Please call back.",
  "max_calls_per_day": 200,
  "retention_days":   30,
  "business": { ...same shape as business.json... }
}
"""

from __future__ import annotations

import json
import sqlite3
import time
import traceback
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Config model
# ---------------------------------------------------------------------------
_TENANTS_DIR = Path(__file__).parent / "tenants"

# Default voice map mirrors the top-level PIPER_VOICES in core_loop
_DEFAULT_VOICE_MAP: dict[str, str] = {
    "en": "en_US-lessac-medium",
    "hi": "hi_IN-pratham-medium",
    "mr": "mr_IN-google-medium",
}


class TenantConfig(BaseModel):
    """Loaded from ``tenants/<id>.json``."""

    id: str
    name: str
    default_language: str = "en"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    voice_map: dict[str, str] = Field(default_factory=lambda: dict(_DEFAULT_VOICE_MAP))
    greeting: str = "Hello, how can I help you?"
    fallback_message: str = (
        "I'm having trouble right now. Please call back in a few minutes."
    )
    max_calls_per_day: int = 200
    retention_days: int = 30
    business: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------
class TenantNotFound(KeyError):
    """Raised when a tenant JSON file does not exist."""


class TenantLimitExceeded(RuntimeError):
    """Raised when a tenant has hit their daily call cap."""


# ---------------------------------------------------------------------------
# In-memory cache (populated on first load per process)
# ---------------------------------------------------------------------------
_cache: dict[str, TenantConfig] = {}


def load_tenant(tenant_id: str) -> TenantConfig:
    """Load and cache a TenantConfig from ``tenants/<id>.json``.

    Raises ``TenantNotFound`` if the file does not exist.
    """
    if tenant_id in _cache:
        return _cache[tenant_id]
    path = _TENANTS_DIR / f"{tenant_id}.json"
    if not path.exists():
        raise TenantNotFound(
            f"Tenant '{tenant_id}' not found. "
            f"Expected file: {path}. "
            f"Copy tenants/example.json → tenants/{tenant_id}.json and customise."
        )
    cfg = TenantConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
    _cache[tenant_id] = cfg
    logger.info(f"Tenant loaded: {tenant_id!r} ({cfg.name})")
    return cfg


def get_tenant(tenant_id: str | None) -> TenantConfig | None:
    """Return TenantConfig for *tenant_id*, or None for single-tenant mode.

    ``None`` and ``"default"`` both return ``None``, preserving the existing
    ``business.json`` code-path in ``core_loop.py``.
    """
    if not tenant_id or tenant_id == "default":
        return None
    return load_tenant(tenant_id)


def list_tenants() -> list[str]:
    """Return IDs of all tenant JSON files found in ``tenants/``."""
    return [p.stem for p in sorted(_TENANTS_DIR.glob("*.json"))]


def reload_tenant(tenant_id: str) -> TenantConfig:
    """Force-reload a tenant from disk (clears cache entry first)."""
    _cache.pop(tenant_id, None)
    return load_tenant(tenant_id)


# ---------------------------------------------------------------------------
# Daily call guardrail
# ---------------------------------------------------------------------------
def _today() -> str:
    return time.strftime("%Y-%m-%d")


def get_today_call_count(tenant_id: str, db_path: Path) -> int:
    """Return the number of calls made by *tenant_id* today."""
    try:
        conn = sqlite3.connect(str(db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        row = conn.execute(
            "SELECT call_count FROM tenant_usage WHERE tenant_id=? AND date=?",
            (tenant_id, _today()),
        ).fetchone()
        conn.close()
        return row[0] if row else 0
    except Exception:  # noqa: BLE001
        logger.warning("Could not read tenant_usage:\n" + traceback.format_exc())
        return 0


def check_daily_limit(cfg: TenantConfig, db_path: Path) -> None:
    """Raise ``TenantLimitExceeded`` if the tenant is at their daily cap.

    Call this before running STT/LLM/TTS to avoid wasting resources.
    """
    if cfg.max_calls_per_day <= 0:
        return  # 0 or negative means unlimited
    count = get_today_call_count(cfg.id, db_path)
    if count >= cfg.max_calls_per_day:
        raise TenantLimitExceeded(
            f"Tenant '{cfg.id}' has reached the daily limit of "
            f"{cfg.max_calls_per_day} calls."
        )


# ---------------------------------------------------------------------------
# Usage tracking
# ---------------------------------------------------------------------------
def record_usage(
    tenant_id: str,
    db_path: Path,
    *,
    stt_ms: int = 0,
    llm_ms: int = 0,
    tts_ms: int = 0,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> None:
    """Upsert a row in ``tenant_usage`` for *tenant_id* on today's date.

    Uses INSERT OR IGNORE + UPDATE to avoid a race condition between two
    concurrent requests for the same tenant on the same day.  Never raises.
    """
    try:
        conn = sqlite3.connect(str(db_path), timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        today = _today()
        # Ensure a row exists
        conn.execute(
            """INSERT OR IGNORE INTO tenant_usage
               (tenant_id, date, call_count,
                stt_ms_total, llm_ms_total, tts_ms_total,
                llm_tokens_in, llm_tokens_out)
               VALUES (?,?,0,0,0,0,0,0)""",
            (tenant_id, today),
        )
        conn.execute(
            """UPDATE tenant_usage SET
               call_count      = call_count      + 1,
               stt_ms_total    = stt_ms_total    + ?,
               llm_ms_total    = llm_ms_total    + ?,
               tts_ms_total    = tts_ms_total    + ?,
               llm_tokens_in   = llm_tokens_in   + ?,
               llm_tokens_out  = llm_tokens_out  + ?
               WHERE tenant_id=? AND date=?""",
            (stt_ms, llm_ms, tts_ms, tokens_in, tokens_out, tenant_id, today),
        )
        conn.commit()
        conn.close()
    except Exception:  # noqa: BLE001
        logger.error("record_usage failed:\n" + traceback.format_exc())


# ---------------------------------------------------------------------------
# Data retention sweep
# ---------------------------------------------------------------------------
def purge_old_rows(db_path: Path) -> int:
    """Delete ``calls`` rows older than each tenant's ``retention_days``.

    Returns the total number of rows deleted.
    Runs at most once per day — cheap enough to call on every startup or
    on a background schedule.  Never raises.
    """
    deleted = 0
    try:
        tenants = [load_tenant(tid) for tid in list_tenants()]
        if not tenants:
            return 0
        conn = sqlite3.connect(str(db_path), timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        for cfg in tenants:
            cutoff = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(time.time() - cfg.retention_days * 86400),
            )
            cur = conn.execute(
                "DELETE FROM calls WHERE tenant_id=? AND timestamp<?",
                (cfg.id, cutoff),
            )
            if cur.rowcount:
                logger.info(
                    f"Purged {cur.rowcount} rows for tenant '{cfg.id}' "
                    f"(older than {cfg.retention_days}d)"
                )
                deleted += cur.rowcount
        conn.commit()
        conn.close()
    except Exception:  # noqa: BLE001
        logger.error("purge_old_rows failed:\n" + traceback.format_exc())
    return deleted
