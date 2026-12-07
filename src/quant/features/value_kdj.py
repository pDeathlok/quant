"""Point-in-time admission calculator for the daily provisional-month value screen."""

from __future__ import annotations


import numpy as np
import pandas as pd

from quant.data.factors import KDJ

ANCHOR = "20241231"
ASHARE = r"(?:60\d{4}|68[89]\d{3})\.SH|(?:00\d{4}|30\d{4})\.SZ|[489]\d{5}\.BJ"
PRICE = ["open", "high", "low", "close", "pre_close"]


def bars(raw, dates, codes=None):
    """Keep valid raw quotes and chronological market sessions, including suspended gaps."""
    parts = []
    for month in dates.str[:6].unique():
        path = raw / "daily_partitioned" / f"year_month={month}" / "data.parquet"
        part = pd.read_parquet(
            path,
            columns=["ts_code", "trade_date", *PRICE, "amount", "vol", "volume"],
            filters=[("ts_code", "in", list(codes))] if codes is not None else None,
        )
        part = part[part.trade_date.isin(dates) & part.ts_code.str.fullmatch(ASHARE)]
        valid = (
            part[PRICE].gt(0).all(axis=1)
            & part.vol.fillna(part.volume).gt(0)
            & part.high.ge(part[["low", "close", "open"]].max(axis=1))
            & part.low.le(part[["high", "close", "open"]].min(axis=1))
        )
        parts.append(part.loc[valid])
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("日行情存在重复股票与交易日")
    return out


def valuations(raw, days, codes):
    parts = []
    for day in days:
        frame = pd.read_parquet(
            raw / "daily_basic" / f"{day}.parquet",
            filters=[("ts_code", "in", list(codes))],
            columns=["ts_code", "trade_date", "pe_ttm"],
        )
        if not frame.trade_date.eq(day).all() or frame.ts_code.duplicated().any():
            raise ValueError(f"估值截面不匹配 {day}")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def annual_roe(reports, dates):
    a = (
        reports.loc[
            reports.end_date.str.endswith("1231", na=False) & reports.ann_date.gt(reports.end_date),
            ["ann_date", "end_date", "roe"],
        ]
        .drop_duplicates()
        .sort_values(["ann_date", "end_date"])
    )
    a.loc[a.duplicated(["ann_date", "end_date"], keep=False), "roe"] = np.nan
    a = a[a.end_date.eq(a.end_date.cummax())].drop_duplicates("ann_date", keep="last")
    left = pd.DataFrame({"date": pd.to_datetime(dates)})
    a = a.assign(ann_date=pd.to_datetime(a.ann_date), end_date=pd.to_datetime(a.end_date))
    v = pd.merge_asof(
        left,
        a,
        left_on="date",
        right_on="ann_date",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=540),
    )
    return pd.Series(v.roe.where((v.date - v.end_date).dt.days.le(730)).to_numpy(), index=dates)


def raw_observations(quotes, pe, annual, dates, listing):
    """Return all base observations before cooldown and before any market/industry gate."""
    q = quotes.set_index("trade_date").reindex(dates)
    scale = (q.close.ffill().shift() / q.pre_close).fillna(1).cumprod()
    adjusted = q[["high", "low", "close"]].mul(scale, axis=0)
    months = dates.str[:6]
    ends = pd.Series(dates, index=dates).groupby(months).last()
    group = adjusted.groupby(months)
    complete = pd.DataFrame(
        {
            "high": group.high.max(),
            "low": group.low.min(),
            "close": adjusted.close.reindex(ends).to_numpy(),
        },
        index=ends.index,
    )
    complete = complete.where(group.close.count().ge(10) & complete.close.notna(), np.nan, axis=0)
    osc = KDJ().compute(complete)
    top = complete.high.rolling(8).max().shift()
    bot = complete.low.rolling(8).min().shift()
    high = np.maximum(group.high.cummax(), top.reindex(months).to_numpy())
    low = np.minimum(group.low.cummin(), bot.reindex(months).to_numpy())
    rsv = 100 * (adjusted.close - low) / (high - low).replace(0, np.nan)
    valid_month = (complete.high.rolling(9).max() - complete.low.rolling(9).min()).gt(0)
    gap = (~valid_month).groupby(valid_month.cumsum()).cumsum()
    weight = ((2 / 3) ** (gap.shift() + 1)).reindex(months).to_numpy()
    prior_k = osc.K.shift().reindex(months).to_numpy()
    k = (prior_k * weight + rsv / 3) / (weight + 1 / 3)
    k = k.where(np.isfinite(prior_k), rsv)
    prior_d = osc.D.shift().reindex(months).to_numpy()
    d = (2 * prior_d + k) / 3
    j = 3 * k - 2 * d.where(np.isfinite(prior_d), k)
    roe = annual_roe(annual, dates)
    pe = pe.reindex(dates).where(lambda x: x.gt(0))
    pr = pe / roe.where(roe.gt(0))
    monthly = pd.DataFrame(
        {"pe": pe.reindex(ends).to_numpy(), "pr": pr.reindex(ends).to_numpy()}, index=ends.index
    ).where(complete.close.notna(), np.nan, axis=0)
    valid = (
        (dates > ANCHOR)
        & (pd.to_datetime(dates) >= pd.Timestamp(listing) + pd.DateOffset(years=10))
        & q.close.notna().groupby(months).cumsum().ge(10)
        & q.amount.rolling(20, min_periods=18).median().ge(50000)
        & pe.le(25)
        & roe.ge(8)
        & k.le(35)
        & j.le(20)
    )
    out = []
    for day in dates[valid]:
        m = monthly.index.get_loc(day[:6])
        prior = monthly.iloc[max(0, m - 119) : m]
        sizes = prior.count() + 1
        ranks = (prior.le([pe[day], pr[day]]).sum() + 1) / sizes
        if sizes.min() >= 108 and ranks.max() <= 0.2:
            out.append(
                dict(
                    day=day,
                    k=float(k[day]),
                    j=float(j[day]),
                    pe=float(pe[day]),
                    roe=float(roe[day]),
                    pe_pct=float(100 * ranks.pe),
                    pr_pct=float(100 * ranks.pr),
                )
            )
    return out


def released(raw, dataset, fields, day):
    columns = ["ts_code", "ann_date", "end_date", *fields]
    if dataset in ("income", "cashflow"):
        columns.extend(["f_ann_date", "report_type"])
    d = pd.read_parquet(raw / (dataset + ".parquet"), columns=columns)
    if "report_type" in d:
        d = d[d.report_type.eq("1")].copy()
    d["available"] = d.ann_date
    if "f_ann_date" in d:
        d["available"] = np.maximum(d.available.fillna(""), d.f_ann_date.fillna(""))
    keys = ["ts_code", "end_date", "available"]
    d = (
        d.loc[
            d.available.str.fullmatch(r"\d{8}", na=False)
            & d.available.ge(d.end_date)
            & d.available.lt(day),
            keys + fields,
        ]
        .drop_duplicates()
        .copy()
    )
    d.loc[d.duplicated(keys, keep=False), fields] = np.nan
    return d.sort_values("available").drop_duplicates(["ts_code", "end_date"], keep="last")


def financial_pass(income, cash, day):
    last = income.groupby("ts_code").end_date.max()
    last = last[
        last.eq(cash.groupby("ts_code").end_date.max().reindex(last.index))
        & last.ge((pd.Timestamp(day) - pd.Timedelta(days=190)).strftime("%Y%m%d"))
    ]
    current = pd.MultiIndex.from_arrays([last.index, last])
    previous = pd.MultiIndex.from_arrays(
        [last.index, last.map(lambda q: str(int(q[:4]) - 1) + q[4:])]
    )

    def values(table, field):
        s = table.set_index(["ts_code", "end_date"])[field]
        return s.reindex(current).to_numpy(), s.reindex(previous).to_numpy()

    a, b = values(income, "n_income_attr_p")
    c, d = values(cash, "n_cashflow_act")
    return last.index[
        np.isfinite([a, b, c, d]).all(axis=0)
        & (a > 0)
        & (a >= 0.8 * b)
        & ((c >= 0) | ((d < 0) & (c > d)))
    ]


def peer_context(code, members, reports, day):
    """Use L2 first and L1 only when no sufficiently covered recent L2 quarter exists."""
    m = members.set_index("ts_code")
    if code not in m.index or m.at[code, "l1_name"] in ("银行", "非银金融"):
        return None
    data = reports[reports.revenue.gt(0)].copy()
    data["cash_ratio"] = 100 * data.n_cashflow_act / data.revenue
    data = data.set_index(["ts_code", "end_date"])[["grossprofit_margin", "cash_ratio"]].dropna()
    start = (pd.Timestamp(day) - pd.Timedelta(days=220)).strftime("%Y%m%d")
    periods = sorted(
        (
            q
            for q in data.index.get_level_values(1).unique()
            if start <= q < day and q[4:] in ("0331", "0630", "0930", "1231")
        ),
        reverse=True,
    )
    for level in ("l2_name", "l1_name"):
        peers = m.index[m[level].eq(m.at[code, level])].drop(code)
        for q in periods:
            prev = str(int(q[:4]) - 1) + q[4:]
            if prev not in data.index.levels[1]:
                continue
            delta = (data.xs(q, level=1) - data.xs(prev, level=1)).reindex(peers).dropna()
            if len(delta) >= max(8, int(np.ceil(len(peers) / 2))):
                a, b = delta.median()
                return dict(
                    industry=m.at[code, level],
                    quarter=q,
                    peer_n=len(delta),
                    margin_change_pp=float(a),
                    cash_change_pp=float(b),
                    improved=int(a > 0) + int(b > 0),
                )
    return None
