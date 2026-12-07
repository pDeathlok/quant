"""Publish the long low-valuation/resilience screen after the daily market close."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from quant.data.atomic_io import atomic_write_json
from quant.features.value_kdj import (
    ANCHOR,
    ASHARE,
    bars,
    financial_pass,
    peer_context,
    raw_observations,
    released,
    valuations,
)

VERSION = "value-kdj-peer-v1"
FOLDER = "value_kdj_long_snapshots"


def _members(api, **query):
    frames = []
    for status in ("Y", "N"):
        part = api.index_member_all(is_new=status, **query)
        if part is None or len(part) >= 2000:
            raise ValueError("申万行业成分响应不完整")
        if not part.empty:
            frames.append(part)
    cols = ["ts_code", "in_date", "out_date", "l1_code", "l1_name", "l2_name"]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


def _active(table, day):
    return table.loc[table.in_date.le(day) & (table.out_date.isna() | table.out_date.gt(day))]


def _next_observation(events, calendar, last, names, day):
    if names is None:
        raise ValueError("风险名称历史响应不完整")
    if names.empty:
        return None
    known = names.dropna(subset=["ann_date", "start_date", "name"])
    for event in events:
        at = event["day"]
        if last and calendar.get_loc(at) - calendar.get_loc(last) < 253:
            continue
        now = known[
            known.ann_date.le(at)
            & known.start_date.le(at)
            & (known.end_date.isna() | known.end_date.ge(at))
        ]
        if now.empty or now.name.str.contains("ST|退", case=False).any():
            continue
        last = at
        if at == day:
            return event


def build(root: Path, day: str, *, api=None):
    raw = root / "data/raw"
    index = (
        pd.read_parquet(raw / "index_000300.SH.parquet").set_index("trade_date").close.sort_index()
    )
    if day not in index.index or not index.index.is_unique or day <= ANCHOR:
        raise ValueError(f"日扫策略需要 {ANCHOR} 之后的有效交易日，收到 {day}")
    index = index.loc[:day]
    calendar = index.index
    today = pd.read_parquet(
        raw / "daily_basic" / f"{day}.parquet", columns=["ts_code", "trade_date", "pe_ttm"]
    )
    if len(today) < 500 or today.ts_code.duplicated().any() or not today.trade_date.eq(day).all():
        raise ValueError("目标日估值截面不完整")
    recent = bars(raw, calendar[-21:])
    if recent.loc[recent.trade_date.eq(day), "ts_code"].nunique() < 500:
        raise ValueError("目标日有效行情不足")
    sessions = int((calendar.str[:6] == day[:6]).sum())
    payload = dict(
        version=VERSION,
        variant="value_kdj",
        signal_date=pd.Timestamp(day).date().isoformat(),
        month_sessions=sessions,
        candidates=[],
        market_return20=float(index.iloc[-1] / index.iloc[-21] - 1),
    )
    if not math.isfinite(payload["market_return20"]) or min(index.iloc[-1], index.iloc[-21]) <= 0:
        raise ValueError("基准区间端点价格无效")
    if sessions < 10:
        return dict(payload, reason="本月尚未满 10 个交易日")
    recent["ratio"] = recent.close / recent.pre_close
    ratios = recent.pivot(index="trade_date", columns="ts_code", values="ratio").reindex(
        calendar[-21:]
    )
    returns = ratios.iloc[-20:].prod(min_count=20) - 1
    n = int(returns.notna().sum())
    down = int(returns.lt(-1e-10).sum())
    if n < 500:
        raise ValueError("连续 20 日的有效行情不足 500 只")
    payload.update(market_count=n, decliners=down)
    if payload["market_return20"] >= 0 or 3 * down < 2 * n:
        return dict(payload, reason="市场未满足近 20 日普跌条件")

    basic = pd.read_parquet(raw / "stock_basic_history.parquet").set_index("ts_code")
    active = basic[
        basic.index.str.fullmatch(ASHARE)
        & basic.list_date.le(day)
        & (basic.delist_date.isna() | basic.delist_date.gt(day))
    ]
    old = active[
        active.list_date.le((pd.Timestamp(day) - pd.DateOffset(years=10)).strftime("%Y%m%d"))
    ]
    pe = today.set_index("ts_code").pe_ttm
    stock_returns = (ratios.iloc[1:].prod(min_count=1) - 1).where(
        ratios.iloc[0].notna() & ratios.iloc[-1].notna()
    )
    symbols = old.index.intersection(pe.index[pe.gt(0) & pe.le(25)]).intersection(
        stock_returns.index[stock_returns.gt(payload["market_return20"])]
    )
    income = released(raw, "income", ["revenue", "n_income_attr_p"], day)
    cash = released(raw, "cashflow", ["n_cashflow_act"], day)
    symbols = symbols.intersection(financial_pass(income, cash, day))
    if symbols.empty:
        return dict(payload, reason="当日无通过财务和抗跌条件的股票")

    # Replay base signals for today's possible entrants, including days that failed later gates.
    # The signed-off starting state precedes all supported dates.
    seed = (
        pd.read_csv(root / "configs/strategies/value_kdj/cooldown_20241231.csv", dtype=str)
        .set_index("ts_code")
        .day
    )
    dates = calendar[calendar >= "20130104"]
    ends = pd.Series(dates, index=dates).groupby(dates.str[:6]).last()
    val_days = dates[
        dates.isin(ends)
        | ((dates > ANCHOR) & (pd.Series(dates).groupby(dates.str[:6]).cumcount().to_numpy() >= 9))
    ]
    price = bars(raw, dates, symbols)
    valuation = valuations(raw, val_days, symbols)
    annual = pd.read_parquet(
        raw / "fina_indicator.parquet", columns=["ts_code", "end_date", "ann_date", "roe"]
    )
    peer_reports = None
    sectors = {}
    for code, q in price.groupby("ts_code"):
        v = valuation[valuation.ts_code.eq(code)].set_index("trade_date").pe_ttm
        events = raw_observations(
            q, v, annual[annual.ts_code.eq(code)], dates, old.at[code, "list_date"]
        )
        if not events or events[-1]["day"] != day:
            continue
        if api is None:
            from quant.data.tushare_fetcher import TushareDataFetcher

            api = TushareDataFetcher(cache_dir=root / "data/cache").pro
        names = api.namechange(ts_code=code, fields="ts_code,name,start_date,end_date,ann_date")
        event = _next_observation(events, calendar, seed.get(code), names, day)
        if not event:
            continue
        membership = _active(_members(api, ts_code=code), day)
        industries = membership[["l1_code", "l1_name", "l2_name"]].drop_duplicates()
        if len(industries) != 1 or industries.iloc[0].l1_name in ("银行", "非银金融"):
            continue
        sector = industries.iloc[0].l1_code
        if sector not in sectors:
            members = _active(_members(api, l1_code=sector), day)
            members = members[members.ts_code.isin(active.index)][
                ["ts_code", "l1_name", "l2_name"]
            ].drop_duplicates()
            sectors[sector] = members[~members.ts_code.duplicated(keep=False)]
        if peer_reports is None:
            margin = released(raw, "fina_indicator", ["grossprofit_margin"], day)
            keys = ["ts_code", "end_date"]
            peer_reports = (
                income[keys + ["revenue"]]
                .merge(cash[keys + ["n_cashflow_act"]], on=keys, validate="one_to_one")
                .merge(margin[keys + ["grossprofit_margin"]], on=keys, validate="one_to_one")
            )
        peer = peer_context(code, sectors[sector], peer_reports, day)
        if peer and peer["improved"]:
            active_names = names.loc[
                names.start_date.le(day) & (names.end_date.isna() | names.end_date.ge(day))
            ]
            label = (
                active_names[active_names.ann_date.le(day)].sort_values("ann_date").iloc[-1]["name"]
            )
            payload["candidates"].append(
                dict(
                    ts_code=code,
                    name=label,
                    stock_return20=float(stock_returns[code]),
                    close=float(q[q.trade_date.eq(day)].iloc[0].close),
                    **event,
                    **peer,
                )
            )
    payload["candidates"].sort(key=lambda x: (-x["improved"], x["ts_code"]))
    return dict(
        payload,
        reason="次日开盘核对成交条件"
        if payload["candidates"]
        else "当日无符合全部准入条件的新信号",
    )


def publish(root, signal_date, *, api=None):
    day = pd.Timestamp(signal_date).strftime("%Y%m%d")
    result = build(root, day, api=api)
    atomic_write_json(result, root / "data" / FOLDER / (day + ".json"))
    return result


def read(folder: Path, signal_date=None):
    if signal_date is None:
        latest = max(folder.glob("[0-9]" * 8 + ".json"), default=None)
        if latest is None:
            raise FileNotFoundError("本次发布尚无低估抗跌筛选结果")
        signal_date = latest.stem
    day = pd.Timestamp(signal_date).strftime("%Y%m%d")
    path = folder / (day + ".json")
    if not path.exists():
        raise FileNotFoundError(f"{signal_date} 的低估抗跌筛选结果尚未发布")
    result = json.loads(path.read_text())
    if (
        result.get("version") != VERSION
        or result.get("signal_date") != pd.Timestamp(day).date().isoformat()
    ):
        raise ValueError("低估抗跌筛选结果版本或日期不匹配")
    return result
