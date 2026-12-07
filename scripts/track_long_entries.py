"""Morning observation and evening reconciliation. No broker connections."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

from quant.application.long_entry_tracking import evaluate, save
from quant.application.value_kdj_long_plan import FOLDER, read
from quant.data.tushare_fetcher import TushareDataFetcher
from quant.webapp.services import _publication_store
from research import etf_long_expanded as etf

ROOT = Path(__file__).resolve().parents[1]
START = "20261202"


def day_rows(frame, day, code):
    if frame is None:
        raise ValueError("行情源响应缺失")
    if frame.empty:
        return frame
    if not frame.trade_date.eq(day).all() or not frame.ts_code.eq(code).all():
        raise ValueError("返回的证券或日期不匹配")
    return frame


def observe(api, item, day, phase, stock):
    code = item["ts_code"]
    common = dict(ts_code=code, name=item.get("name", code), method=item.get("method", "直接首买"))
    for key in ("candidate", "confirmed", "group"):
        if key in item:
            common[key] = item[key]
    try:
        upper = None
        risk = False
        if phase == "open":
            import tushare as ts

            quote = ts.realtime_quote(ts_code=code, src="sina")
            if quote is None or len(quote) != 1 or quote.iloc[0].TS_CODE != code:
                raise ValueError("缺少实时行情")
            q = quote.rename(
                columns={"NAME": "name", "OPEN": "open", "PRE_CLOSE": "pre_close", "VOLUME": "vol"}
            )
            when = pd.Timestamp(str(q.iloc[0].DATE) + " " + str(q.iloc[0].TIME))
            if when.strftime("%Y%m%d") != day or when.strftime("%H%M") < "0925":
                raise ValueError("缺少当日开盘后的时间戳")
            common.update(source="新浪行情", quote_time=when.isoformat())
            if stock:
                name = q.iloc[0]["name"]
                risk = (
                    ("ST" in name.upper() or "退" in name)
                    if isinstance(name, str) and name
                    else None
                )
        else:
            common.update(source="Tushare 日线")
            endpoint = api.daily if stock else api.fund_daily
            q = day_rows(endpoint(ts_code=code, trade_date=day), day, code)
            if stock and len(q):
                n = api.namechange(ts_code=code, fields="ts_code,name,start_date,end_date,ann_date")
                n = n[
                    n.ts_code.eq(code)
                    & n.ann_date.le(day)
                    & n.start_date.le(day)
                    & (n.end_date.isna() | n.end_date.ge(day))
                ].dropna(subset=["name"])
                risk = bool(n.name.str.contains("ST|退", case=False).any()) if len(n) else None
        if stock:
            susp = day_rows(
                api.suspend_d(ts_code=code, trade_date=day, suspend_type="S"), day, code
            )
            for timing in susp.get("suspend_timing", pd.Series(dtype=str)).fillna(""):
                interval = str(timing).strip().split("-")
                if interval == [""] or (
                    len(interval) == 2 and interval[0] <= "09:30" < interval[1]
                ):
                    return dict(
                        common,
                        **evaluate(
                            None,
                            None,
                            stock=True,
                            risk=False,
                            upper=None,
                            volume=None,
                            suspended=True,
                        ),
                    )
                if len(interval) != 2:
                    raise ValueError("开盘停复牌时段待核实")
        if len(q) != 1 or not q.iloc[0].vol > 0:
            raise ValueError("缺少有效开盘成交报价")
        if stock:
            limits = day_rows(api.stk_limit(ts_code=code, trade_date=day), day, code)
            if len(limits) == 1:
                upper = float(limits.iloc[0].up_limit)
        v = q.iloc[0]
        return dict(
            common,
            **evaluate(
                float(v.open),
                float(v.pre_close),
                stock=stock,
                risk=risk,
                upper=upper,
                volume=float(v.vol),
            ),
        )
    except Exception as exc:
        # Persist each unknown independently so other candidates can still be checked.
        reason = (
            str(exc)[:120]
            if isinstance(exc, ValueError)
            else f"数据源核验失败（{type(exc).__name__}）"
        )
        return dict(common, status="待核实", reason=reason, triggered=False, shares=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["open", "close"])
    parser.add_argument("--date")
    args = parser.parse_args()
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    day = args.date or now.strftime("%Y%m%d")
    if day > now.strftime("%Y%m%d") or (args.phase == "open" and day != now.strftime("%Y%m%d")):
        raise ValueError("实时核验仅限当日；禁止未来日期")
    load_dotenv(ROOT / ".env")
    api = TushareDataFetcher().pro
    cal = api.trade_cal(
        exchange="SSE", start_date=day, end_date=day, fields="cal_date,is_open,pretrade_date"
    )
    if cal is None or len(cal) != 1 or cal.iloc[0].cal_date != day:
        raise ValueError("缺少目标日历")
    if not int(cal.iloc[0].is_open):
        print(day, "休市")
        return
    prev = cal.iloc[0].pretrade_date
    folder = _publication_store().view().resolve(ROOT / "data" / FOLDER)
    problems = []
    if prev >= START:
        for stock in (True, False):
            pool = "value_kdj" if stock else "etf_research_expanded"
            try:
                if stock:
                    items = read(folder, prev)["candidates"]
                else:
                    prior = pd.read_csv(etf.OUT / "forward" / (prev + ".csv"), dtype=str)
                    items = prior.loc[
                        prior.status.eq("待次日开盘"),
                        ["ts_code", "name", "group", "method", "candidate", "confirmed"],
                    ].to_dict("records")
                rows = [observe(api, item, day, args.phase, stock) for item in items]
                result = save(ROOT, pool, prev, day, items, args.phase, rows)
                print(pool, prev, day, result["status"], rows)
                if any(r["status"] == "待核实" for r in rows):
                    problems.append(pool + " 报价待核实")
            except (FileNotFoundError, ValueError) as exc:
                problems.append(f"{pool} {exc}")
    if args.phase == "close":
        try:
            cohort = read(folder, day)
            print("个股收盘候选", day, [(r["ts_code"], r["name"]) for r in cohort["candidates"]])
        except (FileNotFoundError, ValueError) as exc:
            problems.append(str(exc))
        etf.run(day, True, api)
    if problems:
        raise RuntimeError(" / ".join(problems))


if __name__ == "__main__":
    main()
