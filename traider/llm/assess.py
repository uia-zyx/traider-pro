"""Ticker assessment: news + price context → BUY/HOLD/SELL."""
from __future__ import annotations

from typing import Any

from traider.llm.client import chat_completions, llm_config, ping_llm
from traider.llm.news import fetch_ticker_news

# Wall-clock ≥30m (30 resampled; 4=4h MOEX code)
_LLM_INTERVALS = {30, 60, 4, 24, 7, 31}

_POS = ("рост", "прибыл", "рекорд", "дивиденд", "upgrade", "buy", "сильн", "опереж")
_NEG = ("падение", "убыт", "штраф", "санкц", "downgrade", "sell", "слаб", "риск", "иск")


def llm_status() -> dict[str, Any]:
    return ping_llm()


def _heuristic(news: list[dict[str, Any]], *, alpha_score: float | None) -> dict[str, Any]:
    text = " ".join(str(n.get("title") or "").lower() for n in news)
    pos = sum(1 for w in _POS if w in text)
    neg = sum(1 for w in _NEG if w in text)
    score = 0.5
    if pos + neg > 0:
        score = 0.5 + 0.35 * (pos - neg) / max(1, pos + neg)
    if alpha_score is not None and 0.0 <= alpha_score <= 1.0:
        score = 0.55 * score + 0.45 * float(alpha_score)
    if score >= 0.58:
        side = "BUY"
    elif score <= 0.42:
        side = "SELL"
    else:
        side = "HOLD"
    points = [n["title"] for n in news[:3] if n.get("title")]
    risks = []
    if not news:
        risks.append("Нет свежих новостей из RSS — оценка слабая")
    if neg > pos:
        risks.append("В заголовках преобладает негатив")
    return {
        "side": side,
        "confidence": round(min(0.85, abs(score - 0.5) * 2 + 0.25), 3),
        "summary": (
            f"Эвристика по {len(news)} заголовкам"
            + (f" и alpha={alpha_score:.2f}" if alpha_score is not None else "")
            + f" → {side}."
        ),
        "points": points or ["Новостной фон нейтральный / пустой"],
        "risks": risks or ["Проверьте первоисточники вручную"],
        "provider": "heuristic",
    }


def _parse_json_content(content: str) -> dict[str, Any]:
    from traider.llm.client import extract_json_object

    return extract_json_object(content)


def assess_ticker(
    *,
    ticker: str,
    interval: int = 30,
    price: float | None = None,
    alpha_score: float | None = None,
    bar_time: int | None = None,
    mode: str = "advisor",
    provider: str = "auto",
) -> dict[str, Any]:
    ticker = ticker.upper().strip()
    interval = int(interval or 30)
    if interval not in _LLM_INTERVALS:
        return {
            "ok": False,
            "error": "LLM-оценка только на интервале ≥30 минут (30 / 1ч / 4ч / 1д…)",
            "min_interval": 30,
            "interval": interval,
        }

    news = fetch_ticker_news(ticker, limit=8)
    if provider == "heuristic":
        h = _heuristic(news, alpha_score=alpha_score)
        return {
            "ok": True,
            "side": h["side"],
            "confidence": h["confidence"],
            "summary": h["summary"],
            "points": h["points"],
            "risks": h["risks"],
            "news": news,
            "provider": "heuristic",
            "model": "heuristic",
            "interval": interval,
            "ticker": ticker,
            "mode": mode,
        }

    if provider not in ("auto", "openai-compat"):
        return {
            "ok": False,
            "error": f"unknown provider: {provider}",
            "ticker": ticker,
            "interval": interval,
            "mode": mode,
        }

    cfg = llm_config()
    prompt_news = "\n".join(
        f"- {n.get('title')} ({n.get('published') or 'n/a'})" for n in news
    ) or "- (новостей нет)"

    system = (
        "Ты торговый аналитик MOEX. Верни ТОЛЬКО один JSON-объект (без markdown, "
        "без рассуждений, без многоточий). Не копируй шаблоны и плейсхолдеры.\n"
        "Обязательные ключи:\n"
        '- "side": строго одно из BUY, HOLD, SELL по смыслу новостей\n'
        '- "confidence": число от 0 до 1\n'
        '- "summary": 2-4 предложения на русском по фактам новостей\n'
        '- "points": массив 1-4 коротких фактов из новостей\n'
        '- "risks": массив 1-3 рисков\n'
        "Учитывай цену и alpha, если даны. Не выдумывай факты вне новостей."
    )
    user = (
        f"Тикер: {ticker}\n"
        f"Интервал: {interval}м (или код {interval})\n"
        f"Режим: {mode}\n"
        f"Цена: {price if price is not None else 'n/a'}\n"
        f"Alpha score [0..1]: {alpha_score if alpha_score is not None else 'n/a'}\n"
        f"Время бара (unix): {bar_time if bar_time is not None else 'n/a'}\n"
        f"Новости:\n{prompt_news}\n"
    )

    raw_content = ""
    try:
        resp = chat_completions(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # flint burns max_tokens on reasoning — force plain JSON completion
            reasoning=False,
            json_mode=True,
            max_tokens=900,
            temperature=0.1,
        )
        raw_content = str(resp.get("content") or "")
        parsed = _parse_json_content(raw_content)
        side = str(parsed.get("side") or "HOLD").upper().strip()
        _SIDE_ALIASES = {
            "BUY": "BUY",
            "LONG": "BUY",
            "BULLISH": "BUY",
            "SELL": "SELL",
            "SHORT": "SELL",
            "BEARISH": "SELL",
            "HOLD": "HOLD",
            "NEUTRAL": "HOLD",
            "WAIT": "HOLD",
        }
        side = _SIDE_ALIASES.get(side, "HOLD")
        conf = float(parsed.get("confidence") or 0.5)
        conf = max(0.0, min(1.0, conf))
        points = [str(x) for x in (parsed.get("points") or [])][:6]
        risks = [str(x) for x in (parsed.get("risks") or [])][:6]
        summary = str(parsed.get("summary") or "").strip() or "Нет краткого вывода"
        _PLACEHOLDER = (
            "краткий вывод",
            "факт1",
            "факт2",
            "риск1",
            "summary text",
            "placeholder",
        )
        joined = " ".join([summary, *points, *risks]).lower()
        if any(p in joined for p in _PLACEHOLDER) or len(summary) < 24:
            raise ValueError("LLM returned placeholder / too-short summary")
        result = {
            "ok": True,
            "side": side,
            "confidence": conf,
            "summary": summary,
            "points": points,
            "risks": risks,
            "news": news,
            "provider": "openai-compat",
            "model": resp.get("model") or cfg["model"],
            "interval": interval,
            "ticker": ticker,
            "mode": mode,
        }
        return result
    except Exception as e:
        snippet = repr(raw_content[:160]) if raw_content else "''"
        err = f"{e} | raw={snippet}"[:400]
        # auto: keep news useful via heuristic; openai-compat: surface the error
        if provider == "auto":
            h = _heuristic(news, alpha_score=alpha_score)
            return {
                "ok": True,
                "side": h["side"],
                "confidence": h["confidence"],
                "summary": h["summary"],
                "points": h["points"],
                "risks": h["risks"],
                "news": news,
                "provider": "heuristic",
                "model": "heuristic",
                "interval": interval,
                "ticker": ticker,
                "mode": mode,
                "llm_error": err,
            }
        return {
            "ok": False,
            "error": err,
            "news": news,
            "provider": "openai-compat",
            "model": cfg["model"],
            "interval": interval,
            "ticker": ticker,
            "mode": mode,
            "llm_error": err,
        }
