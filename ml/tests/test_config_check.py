"""Preflight config check — never prints secret values."""

from mindmap_ml.serving.config_check import check_supabase_config, format_check_report


def test_ok_sb_secret_and_url() -> None:
    r = check_supabase_config(
        url="https://zunpccwjghwpiljwwjpv.supabase.co",
        key="sb_secret_test_value_not_real",
    )
    assert r.ok is True
    assert r.key_kind == "sb_secret"
    assert r.url_ok is True
    report = format_check_report(r)
    assert "sb_secret_test_value_not_real" not in report


def test_rejects_anon_publishable_key() -> None:
    r = check_supabase_config(
        url="https://zunpccwjghwpiljwwjpv.supabase.co",
        key="sb_publishable_abc123",
    )
    assert r.ok is False
    assert r.key_kind == "anon"
    report = format_check_report(r)
    assert "sb_publishable_abc123" not in report
    assert "publishable" in report.lower() or "anon" in report.lower()


def test_rejects_jwt_key() -> None:
    r = check_supabase_config(
        url="https://zunpccwjghwpiljwwjpv.supabase.co",
        key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake.sig",
    )
    assert r.ok is False
    assert r.key_kind == "jwt"
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake.sig" not in format_check_report(r)


def test_rejects_url_as_key() -> None:
    r = check_supabase_config(
        url="https://zunpccwjghwpiljwwjpv.supabase.co",
        key="https://zunpccwjghwpiljwwjpv.supabase.co",
    )
    assert r.ok is False
    assert r.key_kind == "url"


def test_missing_key() -> None:
    r = check_supabase_config(url="https://zunpccwjghwpiljwwjpv.supabase.co", key="")
    assert r.ok is False
    assert r.key_kind == "missing"


def test_bad_url() -> None:
    r = check_supabase_config(url="not-a-url", key="sb_secret_x")
    assert r.ok is False
    assert r.url_ok is False
