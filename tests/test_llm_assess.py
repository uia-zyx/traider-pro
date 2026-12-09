from __future__ import annotations


def test_assess_heuristic_keeps_news(monkeypatch):
    from traider.llm import assess as mod

    monkeypatch.setattr(
        mod,
        "fetch_ticker_news",
        lambda ticker, limit=8: [
            {"title": "SBER рост прибыли", "published": "2026-01-01", "source": "t"},
        ],
    )
    out = mod.assess_ticker(ticker="SBER", interval=30, provider="heuristic")
    assert out["ok"] is True
    assert out["provider"] == "heuristic"
    assert out["news"]
    assert out["side"] in {"BUY", "HOLD", "SELL"}


def test_assess_auto_falls_back_to_heuristic_on_llm_error(monkeypatch):
    from traider.llm import assess as mod

    monkeypatch.setattr(
        mod,
        "fetch_ticker_news",
        lambda ticker, limit=8: [{"title": "Новость", "published": None, "source": "t"}],
    )

    def boom(*a, **k):
        raise RuntimeError("llm down")

    monkeypatch.setattr(mod, "chat_completions", boom)
    monkeypatch.setattr(mod, "llm_config", lambda: {"model": "x", "base_url": "u", "api_key": "k"})
    out = mod.assess_ticker(ticker="SBER", interval=30, provider="auto")
    assert out["ok"] is True
    assert out["provider"] == "heuristic"
    assert out.get("news")
    assert out.get("llm_error")
