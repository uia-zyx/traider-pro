from traider.llm.client import extract_json_object


def test_extract_complete():
    d = extract_json_object('{"side":"BUY","confidence":0.7,"summary":"ok","points":[],"risks":[]}')
    assert d["side"] == "BUY"


def test_extract_truncated_repairs():
    raw = '{"side":"HOLD","confidence":0.5,"summary":"Цена MTLR составляет 35. Новости содержат'
    d = extract_json_object(raw)
    assert d["side"] == "HOLD"
    assert "summary" in d


def test_extract_with_trailing_prose():
    raw = '{"side":"SELL","confidence":0.6,"summary":"bad news","points":["a"],"risks":["b"]}\nSure.'
    d = extract_json_object(raw)
    assert d["side"] == "SELL"


def test_extract_empty_raises():
    try:
        extract_json_object("")
        assert False
    except Exception:
        assert True


def test_extract_strips_control_chars():
    raw = '{"side":"HOLD","confidence":0.5,"summary":"line1\nline2","points":[],"risks":[]}'
    d = extract_json_object(raw)
    assert d["side"] == "HOLD"
    assert "line1" in d["summary"]


def test_extract_repairs_ellipsis():
    raw = '{"side":"HOLD","confidence":0.5,...}'
    d = extract_json_object(raw)
    assert d["side"] == "HOLD"
    assert d["confidence"] == 0.5


def test_extract_truncated_mid_summary():
    raw = (
        '{"side":"HOLD","confidence":0.6,"summary":"Новости по IRAO противоречивы: '
        "прибыль падает, а кубышка тает, что может давить на котировки. "
        'При этом объем торгов в'
    )
    d = extract_json_object(raw)
    assert d["side"] == "HOLD"
    assert d["confidence"] == 0.6
    assert "IRAO" in d["summary"]
