"""Free RSS news fetch for ticker context (no paid APIs)."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

# Common MOEX tickers → search hints (RU)
_TICKER_HINTS: dict[str, str] = {
    "SBER": "Сбербанк",
    "GAZP": "Газпром",
    "LKOH": "Лукойл",
    "GMKN": "Норникель",
    "YDEX": "Яндекс",
    "MTLR": "Мечел",
    "VTBR": "ВТБ",
    "ROSN": "Роснефть",
    "NVTK": "Новатэк",
    "PLZL": "Полюс",
    "MOEX": "Московская биржа",
    "MGNT": "Магнит",
    "TATN": "Татнефть",
    "NLMK": "НЛМК",
    "CHMF": "Северсталь",
    "MTSS": "МТС",
}


def ticker_query(ticker: str) -> str:
    t = ticker.upper().strip()
    hint = _TICKER_HINTS.get(t, t)
    return f"{t} OR {hint} акции"


def _parse_rss(xml_text: str, *, source: str, limit: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    items = root.findall(".//item")
    for it in items[: limit * 2]:
        title = (it.findtext("title") or "").strip()
        if not title:
            continue
        link = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        published = None
        if pub:
            try:
                published = parsedate_to_datetime(pub).isoformat()
            except Exception:
                published = pub
        out.append(
            {
                "title": re.sub(r"\s+", " ", title)[:240],
                "url": link[:500] if link else None,
                "source": source,
                "published": published,
            }
        )
        if len(out) >= limit:
            break
    return out


def fetch_ticker_news(ticker: str, *, limit: int = 8, timeout: float = 8.0) -> list[dict[str, Any]]:
    """Google News RSS (free) + soft dedupe by title."""
    q = ticker_query(ticker)
    url = (
        "https://news.google.com/rss/search?"
        f"q={quote_plus(q)}&hl=ru&gl=RU&ceid=RU:ru"
    )
    req = Request(url, headers={"User-Agent": "traider-pro/0.4 (+rss)"})
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 — public RSS
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return []
    items = _parse_rss(raw, source="google_news", limit=limit)
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for it in items:
        key = it["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(it)
    return uniq
