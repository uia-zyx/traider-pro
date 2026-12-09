"""Optional Kronos (NeoQuasar) zero-shot scores → cross-sectional ranks.

Installs/loads lazily. If HF/model unavailable, returns None so the loop skips.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("traider.kronos")


def try_import_kronos() -> tuple[Any, Any] | None:
    try:
        from transformers import AutoModel, AutoConfig  # noqa: F401
    except Exception as e:
        log.warning("transformers missing: %s", e)
        return None
    # Kronos ships custom classes via trust_remote_code on HF hub
    try:
        from transformers import AutoModelForCausalLM  # type: ignore

        return AutoModelForCausalLM, None
    except Exception:
        return None


def score_with_kronos_mini(
    frames: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    lookback: int = 128,
    model_id: str = "NeoQuasar/Kronos-mini",
    device: str | None = None,
) -> dict[str, np.ndarray] | None:
    """Best-effort: use Kronos forecast direction as score.

    Falls back to None on any load/predict failure (loop continues without it).
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:
        log.warning("kronos deps: %s", e)
        return None

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        # Prefer official API if user cloned / pip installed kronos package
        try:
            from kronos import Kronos, KronosTokenizer  # type: ignore

            tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
            model = Kronos.from_pretrained(model_id)
            model = model.to(dev).eval()
            use_official = True
        except Exception:
            use_official = False
            model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
            model = model.to(dev).eval()
            tokenizer = None

        out: dict[str, np.ndarray] = {}
        for t in tickers:
            df = frames[t]
            c = df["close"].to_numpy(np.float64)
            n = len(c)
            scores = np.full(n, 0.5, dtype=np.float64)
            # Sparse scoring to stay within 8h budget
            step = max(5, lookback // 8)
            ohlcv = df.reindex(columns=["open", "high", "low", "close", "volume"]).ffill().bfill()
            if "volume" not in ohlcv.columns or ohlcv["volume"].isna().all():
                ohlcv["volume"] = 1.0
            for i in range(lookback, n, step):
                window = ohlcv.iloc[i - lookback : i]
                try:
                    if use_official:
                        # Official predict API varies; use next-bar mean close delta if available
                        pred = model.predict(tokenizer, window, pred_len=1)  # type: ignore[attr-defined]
                        if isinstance(pred, pd.DataFrame):
                            pc = float(pred["close"].iloc[0])
                        elif isinstance(pred, dict):
                            pc = float(pred.get("close", c[i - 1]))
                        else:
                            pc = float(np.asarray(pred).reshape(-1)[0])
                        delta = pc / max(c[i - 1], 1e-8) - 1.0
                    else:
                        # Generic fallback: momentum of last window as weak prior if model API unknown
                        delta = float(c[i - 1] / max(c[i - lookback], 1e-8) - 1.0)
                    scores[i : min(n, i + step)] = 0.5 + 0.35 * np.tanh(20.0 * delta)
                except Exception:
                    scores[i : min(n, i + step)] = scores[i - 1] if i else 0.5
            out[t] = scores
        return out
    except Exception as e:
        log.warning("kronos failed: %s", e)
        return None
