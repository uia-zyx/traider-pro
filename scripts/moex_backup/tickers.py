"""Вселенная MOEX-тикеров для бэкапа OHLCV (категории по ТЗ)."""

from __future__ import annotations

# (ticker, category, name, aliases...) — aliases пробуем, если основной тикер пуст
TICKERS: list[tuple[str, str, str, tuple[str, ...]]] = [
    # 1. Консервативные голубые фишки
    ("SBER", "1_bluechip", "Сбербанк", ()),
    ("LKOH", "1_bluechip", "Лукойл", ()),
    ("TRNFP", "1_bluechip", "Транснефть-ап", ()),
    ("TATN", "1_bluechip", "Татнефть ао", ()),
    ("TATNP", "1_bluechip", "Татнефть ап", ()),
    ("SIBN", "1_bluechip", "Газпром нефть", ()),
    ("MOEX", "1_bluechip", "Московская биржа", ()),
    ("IRAO", "1_bluechip", "Интер РАО", ()),
    ("PLZL", "1_bluechip", "Полюс", ()),
    ("NVTK", "1_bluechip", "НОВАТЭК", ()),
    ("PHOR", "1_bluechip", "Фосагро", ()),
    # 2. Growth / FinTech / Tech
    ("YDEX", "2_growth", "Яндекс", ("YNDX",)),
    ("OZON", "2_growth", "Ozon", ()),
    ("T", "2_growth", "Т-Технологии", ("TCSG",)),
    ("HEAD", "2_growth", "HeadHunter", ()),
    ("X5", "2_growth", "X5 Group", ("FIVE",)),
    ("POSI", "2_growth", "Группа Позитив", ()),
    ("ASTR", "2_growth", "Астра", ()),
    ("DIAS", "2_growth", "Диасофт", ()),
    ("MDMG", "2_growth", "Мать и дитя", ()),
    ("SVCB", "2_growth", "Совкомбанк", ()),
    # 3. Циклические
    ("GMKN", "3_cyclical", "Норникель", ()),
    ("CHMF", "3_cyclical", "Северсталь", ()),
    ("NLMK", "3_cyclical", "НЛМК", ()),
    ("MAGN", "3_cyclical", "ММК", ()),
    ("RUAL", "3_cyclical", "РУСАЛ", ()),
    ("ALRS", "3_cyclical", "АЛРОСА", ()),
    ("FLOT", "3_cyclical", "Совкомфлот", ()),
    ("AFLT", "3_cyclical", "Аэрофлот", ()),
    ("MTSS", "3_cyclical", "МТС", ()),
    ("AFKS", "3_cyclical", "АФК Система", ()),
    # 4. Высоковолатильные / спекулятивные
    ("MTLR", "4_speculative", "Мечел ао", ()),
    ("MTLRP", "4_speculative", "Мечел ап", ()),
    ("SMLT", "4_speculative", "Самолёт", ()),
    ("SGZH", "4_speculative", "Сегежа", ()),
    ("SPBE", "4_speculative", "СПБ Биржа", ()),
    ("MVID", "4_speculative", "М.видео", ()),
    ("UGLD", "4_speculative", "ЮГК", ()),
    ("TNSE", "4_speculative", "ТНС энерго", ()),
    ("MISB", "4_speculative", "ТНС энерго Марий Эл", ()),
    ("YKEN", "4_speculative", "Якутскэнерго", ()),
    ("LNZL", "4_speculative", "Лензолото ао", ()),
    ("LNZLP", "4_speculative", "Лензолото ап", ()),
    ("UNAC", "4_speculative", "ОАК", ()),
    ("KROT", "4_speculative", "Красный Октябрь ао", ()),
    ("KROTP", "4_speculative", "Красный Октябрь ап", ()),
]

# MOEX ISS native intervals: 10m → 1h → 1d
INTERVALS: dict[int, str] = {
    10: "10m",
    60: "1h",
    24: "1d",
}

DATE_FROM = "2022-01-01"
