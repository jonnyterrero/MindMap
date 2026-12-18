"""Preflight checks for ML batch configuration (no secret values printed).

Detects missing or mis-shaped Supabase credentials so a manual workflow run
fails fast after a secret fix, without leaking key material into logs.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from typing import Any

_ANON_HINTS = ("anon", "public", "publishable")
_URL_RE = re.compile(r"^https?://[a-z0-9.-]+\.supabase\.co/?$", re.IGNORECASE)


@dataclass(frozen=True)
class ConfigCheckResult:
    ok: bool
    issues: tuple[str, ...]
    key_kind: str  # sb_secret | jwt | anon | url | missing | other | unset
    url_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_key(key: str) -> tuple[str, list[str]]:
    """Return (kind, issues). Never include the raw key in issues."""
    issues: list[str] = []
    if not key:
        return "missing", ["SUPABASE_SERVICE_ROLE_KEY is missing or empty."]
    if key.startswith("eyJ"):
        return "jwt", [
            "SUPABASE_SERVICE_ROLE_KEY looks like a legacy JWT (starts with eyJ). "
            "Use a Secret API key (sb_secret_...), not a JWT or anon key."
        ]
    if key.startswith("sb_publishable") or key.startswith("eyJhbGci"):
        return "anon", [
            "SUPABASE_SERVICE_ROLE_KEY looks like a publishable/anon key. "
            "Batch jobs need a Secret API key (sb_secret_...)."
        ]
    lower = key.lower()
    if any(h in lower for h in _ANON_HINTS) and not key.startswith("sb_secret"):
        issues.append(
            "SUPABASE_SERVICE_ROLE_KEY appears to be an anon/public-style key. "
            "Expected a service-role / Secret API key (sb_secret_...)."
        )
        return "anon", issues
    if key.startswith("http://") or key.startswith("https://"):
        return "url", [
            "SUPABASE_SERVICE_ROLE_KEY looks like a URL. Paste the secret key value, "
            "not the project URL."
        ]
    if key.startswith("sb_secret"):
        return "sb_secret", []
    issues.append(
        "SUPABASE_SERVICE_ROLE_KEY does not start with sb_secret_. "
        "If the batch fails with an auth error, replace it with a Secret API key "
        "from Supabase → Project Settings → API Keys."
    )
    return "other", issues


def _check_url(url: str) -> tuple[bool, list[str]]:
    if not url:
        return False, ["SUPABASE_URL is missing or empty."]
    if not _URL_RE.match(url.strip()):
        return False, [
            "SUPABASE_URL does not look like a https://<ref>.supabase.co project URL."
        ]
    return True, []


def check_supabase_config(
    *,
    url: str | None = None,
    key: str | None = None,
) -> ConfigCheckResult:
    """Validate env (or overrides) without printing secret values."""
    url_val = (url if url is not None else os.environ.get("SUPABASE_URL", "")).strip()
    key_val = (
        key if key is not None else os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    ).strip()
    # Strip accidental whitespace/newlines from pasted secrets.
    key_val = key_val.replace("\r", "").replace("\n", "").strip()

    url_ok, url_issues = _check_url(url_val)
    key_kind, key_issues = _classify_key(key_val)
    issues = tuple(url_issues + key_issues)
    # "other" is a soft warning — still allow the run; hard-fail on clear misconfig.
    hard_fail_kinds = {"missing", "jwt", "anon", "url"}
    ok = url_ok and key_kind not in hard_fail_kinds
    return ConfigCheckResult(ok=ok, issues=issues, key_kind=key_kind, url_ok=url_ok)


def format_check_report(result: ConfigCheckResult) -> str:
    lines = [
        "MindMap ML config check",
        f"  ok: {result.ok}",
        f"  supabase_url_ok: {result.url_ok}",
        f"  service_role_key_kind: {result.key_kind}",
    ]
    if result.issues:
        lines.append("  issues:")
        for issue in result.issues:
            lines.append(f"    - {issue}")
    else:
        lines.append("  issues: (none)")
    return "\n".join(lines)
