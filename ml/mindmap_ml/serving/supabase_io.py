"""All Supabase I/O lives here (the one DB boundary).

Reads entries, upserts predictions. The service-role key is read from the
environment only — never hardcoded, never logged. The ``supabase`` client is an
optional dependency (``pip install 'mindmap-ml[serving]'``) and imported lazily,
so the rest of the package (and its tests) never require it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

import pandas as pd

ENTRIES_TABLE = "mindmap_entries"
PREDICTIONS_TABLE = "mindmap_predictions"
UPSERT_CONFLICT = "user_id,prediction_type,entry_date,model_version"
SUMMARIES_TABLE = "mindmap_ml_summaries"
SUMMARIES_CONFLICT = "user_id,period_end,model_version"
JOURNAL_TABLE = "mindmap_journal_entries"
GRAPHS_TABLE = "mindmap_graphs"
GRAPHS_CONFLICT = "user_id,source_table,source_id,pipeline_version"
CONSENT_TABLE = "consent_records"
PRIVACY_TABLE = "user_privacy_settings"
ML_TRAINING_CONSENT_TYPE = "ml_training"
MED_ADHERENCE_TABLE = "mindmap_medication_adherence"
ENTRY_ROUTINES_TABLE = "mindmap_entry_routines"
WEATHER_TABLE = "mindmap_weather_daily"
BODY_SENSATIONS_TABLE = "mindmap_body_sensations"

# Explicit ML-safe allowlist — never select notes / names / free-text PHI.
ENTRY_SELECT_COLUMNS = (
    "user_id,entry_date,deleted_at,"
    "sleep_minutes,sleep_quality,hrv,"
    "mood_valence,anxiety,depression,mania,focus,productivity,"
    "therapy_minutes,outside_minutes,"
    "migraine,migraine_intensity,migraine_aura,id"
)
MED_ADHERENCE_SELECT = "id,entry_id,was_taken,was_skipped"
ENTRY_ROUTINES_SELECT = "entry_id,completed"
WEATHER_SELECT = "user_id,entry_date,pressure,humidity,temp_max,pressure_change"
BODY_SENSATIONS_SELECT = "id,entry_id,intensity"


class PredictionSink(Protocol):
    def upsert(self, rows: list[dict[str, Any]]) -> int: ...


def get_client() -> Any:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY in environment (see .env.example)."
        )
    try:
        from supabase import create_client
    except ImportError as e:  # pragma: no cover - optional dep
        raise RuntimeError("supabase client not installed — `uv pip install 'mindmap-ml[serving]'`") from e
    return create_client(url, key)


def read_entries(client: Any) -> pd.DataFrame:
    """Read allowlisted entry columns only; soft-deleted rows excluded.

    Never selects ``notes`` or other free-text. The caller owns auth; this uses
    whatever client (service-role) is passed.
    """
    res = (
        client.table(ENTRIES_TABLE)
        .select(ENTRY_SELECT_COLUMNS)
        .is_("deleted_at", "null")
        .execute()
    )
    df = pd.DataFrame(res.data or [])
    if not df.empty and "entry_date" in df.columns:
        df["entry_date"] = pd.to_datetime(df["entry_date"]).dt.date
        if "migraine" in df.columns:
            df["migraine"] = df["migraine"].fillna(False).astype(bool)
    if "deleted_at" in df.columns:
        df = df.drop(columns=["deleted_at"])
    return df


def read_medication_adherence(client: Any) -> pd.DataFrame:
    """Allowlisted adherence rows (IDs + booleans only — never med names/notes)."""
    res = client.table(MED_ADHERENCE_TABLE).select(MED_ADHERENCE_SELECT).execute()
    return pd.DataFrame(res.data or [])


def read_entry_routines(client: Any) -> pd.DataFrame:
    """Allowlisted entry-routine completion flags (never routine names)."""
    res = client.table(ENTRY_ROUTINES_TABLE).select(ENTRY_ROUTINES_SELECT).execute()
    return pd.DataFrame(res.data or [])


def read_weather_daily(client: Any) -> pd.DataFrame:
    """Allowlisted per-user-per-day weather numerics."""
    res = client.table(WEATHER_TABLE).select(WEATHER_SELECT).execute()
    df = pd.DataFrame(res.data or [])
    if not df.empty and "entry_date" in df.columns:
        df["entry_date"] = pd.to_datetime(df["entry_date"]).dt.date
    return df


def read_body_sensations(client: Any) -> pd.DataFrame:
    """Allowlisted sensation intensities (never body-part names or notes)."""
    res = client.table(BODY_SENSATIONS_TABLE).select(BODY_SENSATIONS_SELECT).execute()
    return pd.DataFrame(res.data or [])


def read_ml_training_consented_user_ids(client: Any) -> set[str]:
    """User ids explicitly opted in for population ML training / research.

    Prefer ``user_privacy_settings.ml_training_opt_in``. Fall back to the latest
    ``consent_records`` row of type ``ml_training`` when no privacy row exists.
    Missing data is always treated as opted out. Per-user assistive pipelines
    (Tier-0 summaries, personal predictions, graph) must NOT use this filter.
    """
    opted_in: set[str] = set()
    known_privacy: set[str] = set()

    privacy_res = (
        client.table(PRIVACY_TABLE)
        .select("user_id, ml_training_opt_in")
        .execute()
    )
    for row in privacy_res.data or []:
        uid = str(row["user_id"])
        known_privacy.add(uid)
        if row.get("ml_training_opt_in") is True:
            opted_in.add(uid)

    consent_res = (
        client.table(CONSENT_TABLE)
        .select("user_id, consent_given, created_at")
        .eq("consent_type", ML_TRAINING_CONSENT_TYPE)
        .order("created_at", desc=True)
        .execute()
    )
    seen_consent: set[str] = set()
    for row in consent_res.data or []:
        uid = str(row["user_id"])
        if uid in known_privacy or uid in seen_consent:
            continue
        seen_consent.add(uid)
        if row.get("consent_given") is True:
            opted_in.add(uid)

    return opted_in


def filter_dataframe_by_ml_training_consent(
    df: pd.DataFrame,
    consented_user_ids: set[str],
    *,
    user_col: str = "user_id",
) -> pd.DataFrame:
    """Drop rows whose user is not explicitly opted in for ML training."""
    if df.empty or user_col not in df.columns:
        return df.iloc[0:0].copy() if not df.empty else df.copy()
    mask = df[user_col].astype(str).isin(consented_user_ids)
    return df.loc[mask].reset_index(drop=True)


def read_entries_for_ml_training(client: Any) -> pd.DataFrame:
    """Entries eligible for population training — consented users only."""
    return filter_dataframe_by_ml_training_consent(
        read_entries(client),
        read_ml_training_consented_user_ids(client),
    )


def _fetch_decrypted_journal(url: str, secret: str, since: str | None) -> list[dict[str, Any]]:
    """Pull decrypted journal entries from the Vercel decrypt endpoint (ADR-002).

    The master key lives only in Vercel, so encrypted bodies are decrypted there
    and returned over TLS. Plaintext stays in memory here and is never persisted
    beyond the quoted spans the graph already stores. Uses stdlib urllib so the
    batch gains no new dependency.
    """
    if since:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}since={urllib.parse.quote(since)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {secret}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 (fixed https endpoint)
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"journal decrypt endpoint returned HTTP {e.code} (check ML_JOURNAL_DECRYPT_SECRET / URL)"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"journal decrypt endpoint unreachable: {e.reason}") from e
    entries = payload.get("entries", [])
    if not isinstance(entries, list):
        raise RuntimeError("journal decrypt endpoint returned a malformed payload")
    return entries


def read_journal_entries(client: Any, since: str | None = None) -> pd.DataFrame:
    """Read journal entries the graph pipeline runs over.

    Two sources, chosen by environment:

    * **Decrypt endpoint** (when ``ML_JOURNAL_DECRYPT_URL`` +
      ``ML_JOURNAL_DECRYPT_SECRET`` are set): the Vercel route decrypts
      encrypted bodies and returns plaintext, so the pipeline covers encrypted
      entries without the master key ever reaching this (GitHub Actions)
      environment. See ADR-002.
    * **Direct table read** (fallback, e.g. local/dev without the endpoint):
      selects only the fields the writer needs so encrypted blobs never leave
      the DB. Rows encrypted-only (plaintext ``content`` is null) are skipped,
      exactly as before the endpoint existed.

    ``since`` is an optional ISO-8601 watermark (``updated_at >= since``) that
    bounds how much plaintext a run surfaces; the caller's ``content_sha`` skip
    still prevents recomputing unchanged entries, so a watermark never drops
    work. Soft-deleted rows and blank content are always dropped.
    """
    url = os.environ.get("ML_JOURNAL_DECRYPT_URL")
    secret = os.environ.get("ML_JOURNAL_DECRYPT_SECRET")

    if url and secret:
        df = pd.DataFrame(_fetch_decrypted_journal(url, secret, since))
    else:
        query = (
            client.table(JOURNAL_TABLE)
            .select("id, user_id, entry_date, content, deleted_at")
            .is_("deleted_at", "null")
        )
        if since:
            query = query.gte("updated_at", since)
        res = query.execute()
        df = pd.DataFrame(res.data or [])

    if df.empty:
        return df
    df = df[df["content"].notna() & (df["content"].str.strip() != "")]
    if "entry_date" in df.columns:
        df["entry_date"] = pd.to_datetime(df["entry_date"]).dt.date
    return df.drop(columns=["deleted_at"], errors="ignore").reset_index(drop=True)


class SupabaseSink:
    def __init__(self, client: Any) -> None:
        self.client = client

    def upsert(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        self.client.table(PREDICTIONS_TABLE).upsert(rows, on_conflict=UPSERT_CONFLICT).execute()
        return len(rows)


class SupabaseSummariesSink:
    def __init__(self, client: Any) -> None:
        self.client = client

    def upsert(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        self.client.table(SUMMARIES_TABLE).upsert(rows, on_conflict=SUMMARIES_CONFLICT).execute()
        return len(rows)


def read_graph_shas(client: Any) -> dict[str, str]:
    """Map ``source_id -> content_sha`` for already-built graphs, so the batch
    can skip journal entries whose text hasn't changed."""
    res = client.table(GRAPHS_TABLE).select("source_id, content_sha").execute()
    return {str(r["source_id"]): r["content_sha"] for r in (res.data or [])}


class SupabaseGraphSink:
    def __init__(self, client: Any) -> None:
        self.client = client

    def upsert(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        self.client.table(GRAPHS_TABLE).upsert(rows, on_conflict=GRAPHS_CONFLICT).execute()
        return len(rows)


class CollectingSink:
    """Test/dry-run sink — records rows instead of writing them."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def upsert(self, rows: list[dict[str, Any]]) -> int:
        self.rows.extend(rows)
        return len(rows)
