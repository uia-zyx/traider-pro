"""OpenAI-compatible chat client (OpenRouter / Ollama) via ``openai`` SDK."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


def _read_key_file() -> str | None:
    path = os.environ.get("LLM_KEY_FILE") or "llm.key"
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        return raw.splitlines()[0].strip() if raw else None
    except Exception:
        return None


def llm_config() -> dict[str, Any]:
    key = (os.environ.get("LLM_API_KEY") or "").strip() or (_read_key_file() or "")
    if key.startswith("sk-or-") or "openrouter" in (os.environ.get("LLM_BASE_URL") or ""):
        default_base = "https://openrouter.ai/api/v1"
        default_model = "~recursive/flint-latest:free"
    else:
        default_base = "http://host.docker.internal:11434/v1"
        default_model = "llama3.2"
        if not key:
            key = "ollama"
    base = (os.environ.get("LLM_BASE_URL") or default_base).rstrip("/")
    model = os.environ.get("LLM_MODEL") or default_model
    timeout = float(os.environ.get("LLM_TIMEOUT_SEC") or 120)
    return {"base_url": base, "api_key": key, "model": model, "timeout": timeout}


def _make_client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("package openai is required: pip install openai") from e

    cfg = llm_config()
    kwargs: dict[str, Any] = {
        "base_url": cfg["base_url"],
        "api_key": cfg["api_key"],
        "timeout": cfg["timeout"],
    }
    if "openrouter.ai" in cfg["base_url"]:
        kwargs["default_headers"] = {
            "HTTP-Referer": os.environ.get("LLM_HTTP_REFERER") or "https://traider.local",
            "X-Title": os.environ.get("LLM_APP_TITLE") or "Traider Pro",
        }
    return OpenAI(**kwargs), cfg


def _reasoning_text(msg: Any) -> str:
    parts: list[str] = []
    r = getattr(msg, "reasoning", None)
    if r:
        parts.append(str(r))
    details = getattr(msg, "reasoning_details", None)
    if isinstance(details, list):
        for d in details:
            if isinstance(d, dict) and d.get("text"):
                parts.append(str(d["text"]))
            else:
                t = getattr(d, "text", None)
                if t:
                    parts.append(str(t))
    return "\n".join(parts)


def _coerce_content(content: Any) -> str:
    """Normalize OpenAI content (str | list of parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                t = p.get("text") or p.get("content") or ""
                if t:
                    parts.append(str(t))
            else:
                t = getattr(p, "text", None) or getattr(p, "content", None)
                if t:
                    parts.append(str(t))
        return "\n".join(parts).strip()
    return str(content).strip()


def _message_content(msg: Any) -> str:
    content = _coerce_content(getattr(msg, "content", None))
    if content:
        return content
    # Mine JSON / text from reasoning when content is empty (flint)
    return _json_from_reasoning(_reasoning_text(msg))


_JSON_RETRY_USER = (
    "Предыдущий ответ непригоден. Верни ТОЛЬКО один валидный JSON-объект "
    "одной строкой: ключи side, confidence, summary, points, risks. "
    "side = BUY или HOLD или SELL по новостям; без markdown и без плейсхолдеров."
)


def chat_completions(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    reasoning: bool | None = None,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Chat Completions — OpenRouter-compatible.

    For structured JSON (assess), prefer ``reasoning=False`` so flint does not
    burn the whole ``max_tokens`` budget on chain-of-thought.
    """
    client, cfg = _make_client()
    use_reasoning = reasoning
    if use_reasoning is None:
        # Default: no reasoning for reliability; caller can opt in
        use_reasoning = False

    def _create(
        msgs: list[dict[str, Any]],
        *,
        with_reasoning: bool,
        tokens: int,
        force_json: bool = False,
        reasoning_effort: str = "low",
    ):
        kw: dict[str, Any] = {
            "model": cfg["model"],
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": tokens,
        }
        # Flint has mandatory reasoning; tokens count against max_tokens.
        # Cap CoT with low effort so the answer can land in ``content``.
        if with_reasoning:
            extra: dict[str, Any] = {"reasoning": {"enabled": True, "effort": "high"}}
        else:
            extra = {"reasoning": {"effort": reasoning_effort}}
        if force_json:
            # Prefer native JSON mode; some free models ignore / reject it
            kw["response_format"] = {"type": "json_object"}
        kw["extra_body"] = extra
        try:
            return client.chat.completions.create(**kw)
        except Exception as e:
            err = str(e).lower()
            if force_json and ("response_format" in err or "json" in err or "400" in err):
                kw.pop("response_format", None)
                try:
                    return client.chat.completions.create(**kw)
                except Exception:
                    pass
            if "reasoning" in err or "effort" in err:
                kw["extra_body"] = {"reasoning": {"enabled": bool(with_reasoning)}}
                try:
                    return client.chat.completions.create(**kw)
                except Exception:
                    kw.pop("extra_body", None)
                    return client.chat.completions.create(**kw)
            raise

    # Leave headroom: flint burns hundreds of tokens on mandatory CoT
    budget = max(max_tokens, 1400) if json_mode else max_tokens
    try:
        resp = _create(
            messages,
            with_reasoning=bool(use_reasoning),
            tokens=budget,
            force_json=bool(json_mode),
            reasoning_effort="low",
        )
    except Exception as e:
        raise RuntimeError(f"LLM unreachable: {e}") from e

    choice = (resp.choices or [None])[0]
    if choice is None or choice.message is None:
        raise RuntimeError("LLM empty choices")
    msg = choice.message
    content = _message_content(msg)
    reasoning_details = getattr(msg, "reasoning_details", None)

    # Incomplete / empty / no `{` → fresh JSON-only retry (no poisoned assistant turn)
    if json_mode and not _complete_json(content):
        retry_msgs = list(messages) + [{"role": "user", "content": _JSON_RETRY_USER}]
        try:
            resp2 = _create(
                retry_msgs,
                with_reasoning=False,
                tokens=max(budget, 1600),
                force_json=True,
                reasoning_effort="low",
            )
            choice2 = (resp2.choices or [None])[0]
            if choice2 and choice2.message:
                c2 = _message_content(choice2.message)
                if _complete_json(c2) or (c2.strip() and "{" in c2):
                    content = c2
                    resp = resp2
                    reasoning_details = getattr(
                        choice2.message, "reasoning_details", reasoning_details
                    )
        except Exception:
            pass

    return {
        "content": content,
        "model": getattr(resp, "model", None) or cfg["model"],
        "raw": resp.model_dump() if hasattr(resp, "model_dump") else {},
        "reasoning_details": reasoning_details,
    }


def _complete_json(content: str) -> bool:
    try:
        extract_json_object(content)
        return True
    except Exception:
        return False


def _json_from_reasoning(text: str) -> str:
    if not text:
        return ""
    # Prefer a complete object that looks like our schema
    for m in re.finditer(
        r"\{[^{}]*\"side\"\s*:\s*\"[^\"]+\"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        text,
        re.S,
    ):
        cand = m.group(0)
        if _complete_json(cand):
            return cand
    matches = list(re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.S))
    if matches:
        return matches[-1].group(0)
    # Truncated JSON inside CoT: cut at first prose line after a key
    m = re.search(r"\{\s*\"side\"[\s\S]*", text)
    if not m:
        m = re.search(r"\{[\s\S]*", text)
    if not m:
        return ""
    blob = m.group(0)
    cut = re.search(r"\n\s*(?:We need|I need|Need |The |Ответь|Итак)", blob)
    if cut:
        blob = blob[: cut.start()]
    return blob


def _strip_ctrl(s: str) -> str:
    """LLM often puts raw newlines inside JSON strings → 'Invalid control character'."""
    return "".join(" " if ord(c) < 32 else c for c in s)


def _repair_ellipsis(blob: str) -> str:
    """Models often copy prompt ellipsis: {"side":"HOLD","confidence":0.5,...}."""
    # Trailing ,... or ... before } / ]
    blob = re.sub(r",\s*\.\.\.\s*(?=[}\]])", "", blob)
    blob = re.sub(r"(?<=[{[,])\s*\.\.\.\s*(?=[}\]])", "", blob)
    # Bare ... as a value
    blob = re.sub(r":\s*\.\.\.\s*(?=[,}])", ': ""', blob)
    blob = re.sub(r'(["\]])\s*\.\.\.\s*(?=[,\]])', r"\1", blob)
    return blob


def _close_truncated_json(blob: str) -> str:
    """Best-effort close of flint cutoffs mid-string / mid-array / mid-object."""
    s = blob.rstrip().rstrip(",")
    if s.count('"') % 2 == 1:
        # Mid-value: ..."summary":"partial…  → close the string
        if re.search(r':\s*"[^"]*$', s):
            s += '"'
        else:
            # Incomplete key: ,"poi  → drop it
            s = re.sub(r',?\s*"[^"]*$', "", s)
    s = s.rstrip().rstrip(",")
    if re.search(r":\s*$", s):
        s += 'null'
    if re.search(r"\[\s*$", s):
        s += "]"
    s += "]" * max(0, s.count("[") - s.count("]"))
    s += "}" * max(0, s.count("{") - s.count("}"))
    return s


def _parse_json_blob(blob: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(blob)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    try:
        obj = json.loads(blob)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Progressive trim: walk back to last comma / brace and re-close
    for cut in range(len(blob), max(0, len(blob) - 400), -1):
        if blob[cut - 1] not in ',}"':
            continue
        repaired = _close_truncated_json(blob[:cut])
        try:
            obj = json.loads(repaired)
            if isinstance(obj, dict) and obj:
                return obj
        except json.JSONDecodeError:
            continue
    repaired = _close_truncated_json(blob)
    obj = json.loads(repaired)
    if not isinstance(obj, dict):
        raise json.JSONDecodeError("not object", blob, 0)
    return obj


def extract_json_object(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    if not content:
        raise json.JSONDecodeError("empty", content, 0)
    # Strip markdown fences if any
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content).strip()
    i = content.find("{")
    if i < 0:
        raise json.JSONDecodeError("no object", content, 0)
    blob = _repair_ellipsis(_strip_ctrl(content[i:]))
    return _parse_json_blob(blob)


def ping_llm() -> dict[str, Any]:
    cfg = llm_config()
    try:
        client, _ = _make_client()
        _ = client.models.list()
        return {"ok": True, "base_url": cfg["base_url"], "model": cfg["model"]}
    except Exception as e:
        return {
            "ok": False,
            "error": str(e)[:240],
            "base_url": cfg["base_url"],
            "model": cfg["model"],
        }
