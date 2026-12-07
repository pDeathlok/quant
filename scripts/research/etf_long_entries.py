"""Reproduce the frozen first ETF long-horizon cohort and export the forward watchlist."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data.atomic_io import atomic_write_csv, atomic_write_parquet
from quant.data.factors import KDJ
from quant.data.tushare_fetcher import TushareDataFetcher

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/research/etf_long_entries_20261202"
SOURCE = ROOT / "data/research/short_side_ownership"
CODES = (
    "159338.SZ",
    "159915.SZ",
    "159949.SZ",
    "510050.SH",
    "510300.SH",
    "510500.SH",
    "512100.SH",
    "588000.SH",
)
KEY = ["ts_code", "trade_date"]


def load(code, end, refresh, api):
    tables = []
    for field in ("fund_daily", "fund_adj"):
        files = sorted((SOURCE / field).glob(code + "_*.parquet"))
        extra = OUT / "sources" / (field + "_" + code + ".parquet")
        original = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        added = pd.read_parquet(extra) if extra.exists() else original.iloc[:0]
        existing = pd.concat([original, added], ignore_index=True)
        if refresh and existing.trade_date.max() < end:
            start = (pd.Timestamp(existing.trade_date.max()) + pd.Timedelta(days=1)).strftime(
                "%Y%m%d"
            )
            fresh = getattr(api, field)(ts_code=code, start_date=start, end_date=end)
            if (
                fresh is None
                or fresh.empty
                or fresh.trade_date.max() != end
                or not fresh.ts_code.eq(code).all()
            ):
                raise ValueError(f"{code} {field} 未更新到 {end}")
            added = pd.concat([added, fresh], ignore_index=True)
            existing = pd.concat([original, added], ignore_index=True)
            if existing.duplicated(KEY).any():
                raise ValueError(f"{code} {field} 重复行")
            atomic_write_parquet(added, extra, index=False)
        tables.append(existing[existing.trade_date.le(end)])
    q = tables[0].merge(tables[1][KEY + ["adj_factor"]], on=KEY, how="left", validate="one_to_one")
    for column in ("open", "pre_close", "close", "high", "low", "adj_factor", "vol", "amount"):
        q[column] = pd.to_numeric(q[column], errors="raise").astype(float)
    if q.adj_factor.isna().any() or q.adj_factor.le(0).any():
        raise ValueError(f"{code} 无完整复权因子")
    return q.set_index("trade_date").sort_index()


def signals(q):
    ok = q[["low", "open", "close", "high", "pre_close", "vol"]].gt(0).all(axis=1)
    adj = q[["high", "low", "close"]].mul(q.adj_factor, axis=0).where(ok, axis=0)
    month = q.index.str[:6]
    monthbar = adj.groupby(month).agg({"high": "max", "low": "min", "close": "last"})
    monthbar = monthbar.where(adj.close.groupby(month).count().ge(10), axis=0)
    osc = KDJ().compute(monthbar).shift(1).reindex(month)
    cheap = (osc.K.le(35) & osc.J.le(20)).to_numpy()
    liquid = q.amount.where(ok).rolling(20, min_periods=18).median().ge(20000)
    raw = np.flatnonzero(cheap & liquid & ok)
    last = -253
    for i in raw:
        if i - last >= 253:
            yield i
            last = i


def replay(q, code):
    days = q.index
    adj = q.close * q.adj_factor
    reversal = adj.gt((q.high * q.adj_factor).shift()) & q.vol.gt(0)
    rows = []
    for i in signals(q):
        for mode in ("直接首买", "突破前高"):
            base = dict(
                ts_code=code,
                candidate=days[i],
                method=mode,
                mature=i + 252 < len(q),
                confirmed=None,
                open_day=None,
                status="等待确认",
                triggered=False,
                shares=0,
            )
            signal = i
            if mode == "突破前高":
                matches = np.flatnonzero(reversal.iloc[i + 1 : i + 11])
                if not len(matches):
                    if i + 10 < len(q):
                        base["status"] = "确认到期"
                    rows.append(base)
                    continue
                signal = i + 1 + int(matches[0])
            base["confirmed"] = days[signal]
            if signal + 1 >= len(q):
                rows.append(dict(base, status="待次日开盘"))
                continue
            j = signal + 1
            entry = q.iloc[j]
            base["open_day"] = days[j]
            if (
                not np.isfinite([entry.open, entry.pre_close, entry.vol]).all()
                or min(entry.open, entry.pre_close, entry.vol) <= 0
            ):
                rows.append(dict(base, status="缺有效报价"))
                continue
            if abs(round(1000 * entry.open) - round(1000 * entry.pre_close)) * 100 > 3 * round(
                1000 * entry.pre_close
            ):
                rows.append(dict(base, status="跳空超限"))
                continue
            base["triggered"] = True
            shares = int(40000 // (100 * entry.open)) * 100
            while shares and shares * entry.open + max(5, shares * entry.open * 0.0015) > 40000:
                shares -= 100
            if not shares:
                rows.append(dict(base, status="预算不足一手"))
                continue
            invested = shares * entry.open + max(5, shares * entry.open * 0.0015)
            base.update(status="模拟建仓", shares=shares, price=entry.open, invested=invested)
            for h in (126, 252):
                units = shares * q.adj_factor.iloc[j + 1 : i + h + 1] / entry.adj_factor
                gross = units * q.open.reindex(units.index)
                ret = (gross - (gross * 0.0015).clip(lower=5)) / invested - 1
                wins = ret[ret.ge(0.1) & q.vol.reindex(ret.index).gt(0)]
                if len(wins):
                    day = wins.index[0]
                    r = wins.iloc[0]
                elif i + h < len(q) and q.vol.iloc[i + h] > 0 and q.close.iloc[i + h] > 0:
                    day = days[i + h]
                    value = units[day] * q.close[day]
                    r = (value - max(5, value * 0.0015)) / invested - 1
                else:
                    continue
                base.update(
                    {
                        f"exit{h}": day,
                        f"hit{h}": bool(len(wins) or r >= 0.1),
                        f"net{h}": r,
                        f"budget{h}": r * invested / 100000,
                    }
                )
            rows.append(base)
    return rows


def run(end, refresh=False, api=None):
    cal = pd.read_parquet(
        ROOT / "data/raw/index_000300.SH.parquet", columns=["trade_date"]
    ).trade_date.sort_values()
    cal = pd.Index(cal[cal.between("20190101", end)])
    if not len(cal) or cal[-1] != end:
        raise ValueError(f"缺少 {end} 的交易日历")
    records = []
    for code in CODES:
        q = load(code, end, refresh, api)
        if q.index.max() != end:
            raise ValueError(f"{code} 缺少 {end} 的行情")
        records.extend(replay(q.reindex(cal), code))
    df = pd.DataFrame(records)
    atomic_write_csv(df, OUT / "observations.csv", index=False)
    active = df[df.status.isin(["等待确认", "待次日开盘"]) | df.candidate.eq(end)]
    print(
        "ETF 收盘观察",
        active[["ts_code", "candidate", "method", "confirmed", "status"]].to_dict("records"),
    )
    snapshot = OUT / "forward" / (end + ".csv")
    if snapshot.exists():
        if snapshot.read_text() != active.to_csv(index=False):
            raise ValueError(f"{end} 已留存的 ETF 前瞻名单与重算不同，需复核数据修订")
    else:
        atomic_write_csv(active, snapshot, index=False)
    summary = []
    for mode, g in df[df.mature].groupby("method"):
        bought = g[g.shares.gt(0)]
        for h in (126, 252):
            summary.append(
                dict(
                    method=mode,
                    horizon=h,
                    candidates=len(g),
                    confirmed=g.confirmed.notna().sum(),
                    triggered=g.triggered.sum(),
                    opened=len(bought),
                    hits=bought[f"hit{h}"].eq(True).sum(),
                    unresolved=bought[f"net{h}"].isna().sum(),
                    months=bought.candidate.str[:6].nunique(),
                    mean=bought[f"net{h}"].mean(),
                    budget=bought[f"budget{h}"].mean(),
                    worst=bought[f"net{h}"].min(),
                )
            )
    table = pd.DataFrame(summary)
    atomic_write_csv(table, OUT / "summary.csv", index=False)
    print(table.to_string(index=False))
    print(
        "as_of",
        end,
        "新候选",
        df[df.candidate.eq(end)].ts_code.nunique(),
        "待开盘",
        df[df.status.eq("待次日开盘")].shape[0],
    )
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", required=True)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    if args.update:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    run(args.through, args.update, TushareDataFetcher().pro if args.update else None)
