"""Paper first-entry checks associated with the published candidate cohort."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

from quant.data.atomic_io import atomic_write_json


def cohort_key(items):
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def ledger_path(root, pool, day, items, phase):
    return (
        root
        / "data/long_entry_observations"
        / pool
        / day
        / (cohort_key(items) + "." + phase + ".json")
    )


def tracked(root, pool, date, items):
    day = date.replace("-", "")
    for phase in ("close", "open"):
        path = ledger_path(root, pool, day, items, phase)
        if path.exists():
            return json.loads(path.read_text())
    return {"status": "等待次交易日开盘核验" if items else "当日无候选", "rows": []}


def evaluate(open_price, pre_close, *, stock, risk, upper, volume, suspended=False):
    base = {"triggered": False, "shares": 0}
    if suspended:
        return dict(base, status="跳过", reason="开盘停牌")
    if risk:
        return dict(base, status="跳过", reason="风险状态")
    if stock and risk is None:
        return dict(base, status="待核实", reason="风险状态未知")
    if not all(
        isinstance(x, (int, float)) and math.isfinite(x) and x > 0
        for x in (open_price, pre_close, volume)
    ):
        return dict(base, status="待核实", reason="缺少有效开盘成交报价")
    scale = 100 if stock else 1000
    op, ref = round(open_price * scale), round(pre_close * scale)
    base.update(open=open_price, pre_close=pre_close, gap_pct=100 * (op / ref - 1))
    if abs(op - ref) * 100 > 3 * ref:
        return dict(base, status="跳过", reason="开盘跳空超过 3%")
    if stock and (upper is None or not math.isfinite(upper) or upper <= 0):
        return dict(base, status="待核实", reason="缺涨停价")
    if stock and op >= round(upper * scale):
        return dict(base, status="跳过", reason="开盘封涨停，保守跳过")
    rate = 0.00125 if stock else 0.0015
    qty = int(40000 // (100 * open_price)) * 100
    while qty and qty * open_price + max(5, round(qty * open_price * rate, 2)) > 40000:
        qty -= 100
    return dict(
        base,
        triggered=True,
        shares=qty,
        status="模拟首仓" if qty else "触发未建仓",
        reason="满足首买条件" if qty else "预算不足一手",
    )


def save(root, pool, prev, day, items, phase, rows):
    result = dict(
        status="核验完成" if all(r["status"] != "待核实" for r in rows) else "有待核实项",
        candidate_date=prev,
        execution_date=day,
        phase=phase,
        recorded_at=datetime.now(timezone.utc).isoformat(),
        rows=rows,
    )
    atomic_write_json(result, ledger_path(root, pool, prev, items, phase))
    return result
