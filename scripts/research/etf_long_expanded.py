"""Frozen multi-sector ETF universe, using the original long-entry simulator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pandas as pd
from dotenv import load_dotenv

from quant.data.atomic_io import atomic_write_csv, atomic_write_parquet
from quant.data.tushare_fetcher import TushareDataFetcher

try:
    from . import etf_long_entries as original
except ImportError:  # Direct CLI invocation
    import etf_long_entries as original

ROOT = original.ROOT
OUT = ROOT / "reports/research/etf_long_expanded_20261202"
BASKET = ROOT / "configs/research/etf_long_basket_20261202.csv"
START = "20261202"
BAR = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"]
ADJ = ["ts_code", "trade_date", "adj_factor"]


def fetch(api, method, fields, **args):
    for attempt in range(4):
        try:
            f = getattr(api, method)(fields=",".join(fields), **args)
            if f is None or len(f) >= 5000 or f.duplicated(["ts_code", "trade_date"]).any():
                raise ValueError(f"{method} 缺失、截断或重复")
            return f
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def joined(bars, adj):
    q = bars[BAR].merge(adj[ADJ], on=["ts_code", "trade_date"], how="left", validate="one_to_one")
    for col in BAR[2:] + ["adj_factor"]:
        q[col] = pd.to_numeric(q[col], errors="raise").astype(float)
    if q.adj_factor.isna().any() or q.adj_factor.le(0).any():
        raise ValueError("成交行情缺少有效复权因子")
    return q.sort_values(["ts_code", "trade_date"])


def bootstrap(item):
    path = OUT / "sources" / (item.ts_code + ".parquet")
    if path.exists():
        return
    if item.ts_code in original.CODES:
        q = original.load(item.ts_code, START, False, None).reset_index()
        q = q[BAR + ["adj_factor"]]
    else:
        api = TushareDataFetcher().pro
        params = dict(
            ts_code=item.ts_code, start_date=max(item.list_date, "20190101"), end_date=START
        )
        prices = fetch(api, "fund_daily", BAR, **params)
        factors = fetch(api, "fund_adj", ADJ, **params)
        q = joined(prices, factors)
    if q.empty or not q.ts_code.eq(item.ts_code).all() or q.trade_date.max() != START:
        raise ValueError(f"{item.ts_code} 首批历史不完整")
    atomic_write_parquet(q, path, index=False)


def day_slice(day, basket, refresh, api):
    path = OUT / "sources" / "days" / (day + ".parquet")
    if not path.exists():
        if not refresh:
            raise FileNotFoundError(path)
        bars = fetch(api, "fund_daily", BAR, trade_date=day)
        factors = fetch(api, "fund_adj", ADJ, trade_date=day)
        if (
            len(bars) < 500
            or not bars.trade_date.eq(day).all()
            or not factors.trade_date.eq(day).all()
        ):
            raise ValueError(f"{day} ETF 全市场行情截面缺失")
        bars = bars[bars.ts_code.isin(basket.ts_code)]
        if bars.ts_code.nunique() < 0.9 * len(basket):
            raise ValueError(f"{day} 扩围基金报价覆盖不足")
        atomic_write_parquet(joined(bars, factors), path, index=False)
    return pd.read_parquet(path)


def summarize(g, h):
    b = g[g.shares.gt(0)]
    return dict(
        candidates=len(g),
        opened=len(b),
        hits=int(b[f"hit{h}"].eq(True).sum()),
        unresolved=int(b[f"net{h}"].isna().sum()),
        mean=b[f"net{h}"].mean(),
        budget=b[f"budget{h}"].mean(),
        worst=b[f"net{h}"].min(),
        months=b.candidate.str[:6].nunique(),
    )


def run(end, refresh=False, api=None):
    basket = pd.read_csv(BASKET, dtype=str)
    cal = pd.read_parquet(
        ROOT / "data/raw/index_000300.SH.parquet", columns=["trade_date"]
    ).trade_date.sort_values()
    cal = pd.Index(cal[cal.between("20190101", end)])
    if end < START or not len(cal) or cal[-1] != end or not cal.is_unique:
        raise ValueError(f"无有效交易日历 {end}")
    additional = [day_slice(d, basket, refresh, api) for d in cal[cal > START]]
    extra = pd.concat(additional, ignore_index=True) if additional else None
    records = []
    for item in basket.itertuples(index=False):
        q = pd.read_parquet(OUT / "sources" / (item.ts_code + ".parquet"))
        if extra is not None:
            q = pd.concat([q, extra[extra.ts_code.eq(item.ts_code)]], ignore_index=True)
        if not q.ts_code.eq(item.ts_code).all() or q.trade_date.duplicated().any():
            raise ValueError(f"{item.ts_code} 行情主键不匹配")
        for row in original.replay(q.set_index("trade_date").reindex(cal), item.ts_code):
            row.update(group=item.group, name=item.csname, index_name=item.index_name)
            records.append(row)
    df = pd.DataFrame(records)
    active = df[df.status.isin(["等待确认", "待次日开盘"]) | df.candidate.eq(end)]
    snapshot = OUT / "forward" / (end + ".csv")
    if snapshot.exists() and snapshot.read_text() != active.to_csv(index=False):
        raise ValueError(f"{end} 扩围前瞻名单发生修订")
    if not snapshot.exists():
        atomic_write_csv(active, snapshot, index=False)
    atomic_write_csv(df, OUT / "observations.csv", index=False)
    cohort = df[df.mature]
    summary = []
    for mode, g in cohort.groupby("method"):
        for label, subset in [("全部", g), *g.groupby("group")]:
            for h in (126, 252):
                summary.append(dict(group=label, method=mode, horizon=h, **summarize(subset, h)))
    atomic_write_csv(pd.DataFrame(summary), OUT / "summary.csv", index=False)
    print(
        "扩围 ETF 收盘观察",
        end,
        active[["ts_code", "name", "group", "candidate", "method", "confirmed", "status"]].to_dict(
            "records"
        ),
    )
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--through", required=True)
    p.add_argument("--update", action="store_true")
    p.add_argument("--bootstrap", action="store_true")
    args = p.parse_args()
    if args.update or args.bootstrap:
        load_dotenv(ROOT / ".env")
    if args.bootstrap:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(bootstrap, pd.read_csv(BASKET, dtype=str).itertuples(index=False)))
    run(args.through, args.update, TushareDataFetcher().pro if args.update else None)
