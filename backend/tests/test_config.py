import pytest


def test_settings_loads_from_env(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3")
    from app.config import Settings

    s = Settings(_env_file=None)
    assert s.deepgram_api_key.get_secret_value() == "dg-test"
    assert s.ollama_base_url == "http://localhost:11434/v1"
    assert s.ollama_model == "llama3"
    assert s.allowed_origins == ["http://localhost:3000"]


def test_allowed_origins_csv(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "x")
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000,https://example.com")
    from app.config import Settings

    s = Settings(_env_file=None)
    assert s.allowed_origins == ["http://localhost:3000", "https://example.com"]


def test_missing_key_fails_loud(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    from app.config import Settings

    with pytest.raises(Exception):
        Settings(_env_file=None)


def test_mask_key_short_secret():
    from app.config import mask_key
    out = mask_key("dg-verysecretvalue")
    assert out.startswith("dg-")
    assert "verysecretvalue" not in out
    assert "len=" in out


def test_mask_key_empty():
    from app.config import mask_key
    assert mask_key("") == "<empty>"


def test_settings_repr_does_not_leak_secret(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-shouldnotappear")
    from app.config import Settings

    s = Settings(_env_file=None)
    r = repr(s)
    assert "shouldnotappear" not in r


def test_log_key_presence_returns_masked_entries(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-abcdefghij")
    from app.config import Settings, log_key_presence

    s = Settings(_env_file=None)
    out = log_key_presence(s)
    assert set(out.keys()) == {"DEEPGRAM_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"}
    assert "abcdefghij" not in out["DEEPGRAM_API_KEY"]
    assert "len=" in out["DEEPGRAM_API_KEY"]
