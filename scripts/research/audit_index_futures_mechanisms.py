"""Cross-check independent shadow gates against previously executed C++ gates."""
import json

import numpy as np

from index_futures_mechanism_diagnostics import OUT, ROOT, PROFILES, shadow_candidates
from index_futures_volatility import VolatilityReplay


def main() -> None:
    engine = VolatilityReplay()
    tail = np.load(ROOT/"auxiliary_roles/tail_scenarios.npy")
    counts = 0; candidate_counts = 0; eligible_dates = set(); paths = 0
    for year in range(2022, 2027):
        for path in sorted((ROOT/"auxiliary_roles"/str(year)/"ledgers").glob(f"{year}0101_*_audit.npz")):
            stem = path.name
            if "_alpha_" not in stem and "_hedge_" not in stem:
                continue
            role = "alpha" if "_alpha_" in stem else "hedge"
            profile = stem.split(f"_{role}_")[1].removesuffix("_audit.npz")
            config = PROFILES[profile]
            data = np.load(path); daily, actions, schedule = data["daily"], data["actions"], data["schedule"]
            start = next(i for i, day in enumerate(engine.dates) if day >= f"{year}0101")
            paths += 1
            for k in range(1, len(daily)):
                d = start+k; c = int(actions[k, 0])
                if c < 0 or np.abs(daily[k-1, 14:18]).sum() != 1 or not daily[k, 14+c]:
                    continue
                if not engine.old.calendar[d] or (role == "hedge") != bool(actions[k, 3]):
                    continue
                side = int(daily[k-1, 14+c]); code = int(daily[k-1, 10+c]); opened = int(daily[k-1, 30+c])
                state = engine.old.forecast[opened, d-opened, c, int(config.model_fee == .0006)]
                mu = state[0]*state[3]
                if not np.isfinite(mu):
                    continue
                opening = engine.audit_prices["opening"][d, code]*engine.data[d, c, 4]
                records = shadow_candidates(engine, tail, d, c, side, int(schedule[d]), daily[k-1, 1],
                                            opening, code, mu, bool(actions[k, 3]), profile)
                expected = [sum(r["signal_ok"] for r in records),
                            sum(r["signal_ok"] and r["funds_ok"] for r in records),
                            sum(r["signal_ok"] and r["funds_ok"] and r["sigma_ok"] and r["es_ok"] for r in records)]
                np.testing.assert_array_equal(expected, actions[k, 10:13], err_msg=f"{path.name}:{engine.dates[d]}")
                eligible = [r for r in records if all(r[g] for g in ("signal_ok", "funds_ok", "sigma_ok", "es_ok", "utility_ok"))]
                expected_choice = (2 if role == "alpha" else 3) if eligible else 0
                assert actions[k, 4] == expected_choice, (path.name, engine.dates[d], expected_choice, actions[k, 4])
                if eligible:
                    selected = max(eligible, key=lambda r: r["utility_edge"])
                    assert engine.products[int(actions[k, 1])] == selected["aux_product"]
                counts += 1; candidate_counts += len(records); eligible_dates.add(engine.dates[d])
    result = dict(paths=paths, exact_native_gate_state_checks=counts, candidate_checks=candidate_counts,
                  unique_market_dates=len(eligible_dates), matched=True, final_choice_and_product_match=True)
    (OUT/"shadow_gate_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
