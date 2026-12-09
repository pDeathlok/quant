"""Validate workspace outputs and commit the audited publication generation."""
from __future__ import annotations

from collections.abc import Callable
from time import monotonic
from typing import Any

import pandas as pd

from quant.infrastructure.publication import PublicationStore, current_publication


def publish_dependency_gate(
    results: dict[str, Any],
    target_date: str,
    *,
    refresh_scope: str,
    executed_callbacks: set[str],
    strict_core: bool,
    store_factory: Callable[[], PublicationStore],
    validate_contract: Callable[..., dict[str, Any]],
    phase: str,
    strict_freshness: bool,
) -> dict[str, Any]:
    gate_started = monotonic()
    timings = results.setdefault("finalization_timings", {}) if phase == "postflight" else {}
    if phase == "postflight":
        from quant.application.daily_dependencies import DEFAULT_DAILY_DEPENDENCY_REGISTRY
        from quant.routine.default_operations import COMPOSED_OPERATION_GROUPS

        active_operations = {
            DEFAULT_DAILY_DEPENDENCY_REGISTRY.nodes[node].operation_id
            for node in DEFAULT_DAILY_DEPENDENCY_REGISTRY.required_node_ids(refresh_scope)
        }
        core_operations = {
            operation for key in ("feature_stage_dag", "output_dag")
            for operation in (results.get(key) or {}).get("operations", ())
        }
        callback_members = {
            member for operation in executed_callbacks
            for member in COMPOSED_OPERATION_GROUPS.get(operation, (operation,))
        } & active_operations
        missing = active_operations - core_operations - callback_members
        results["operation_execution_audit"] = {
            "active_operation_count": len(active_operations),
            "core_operations": sorted(core_operations),
            "callback_operations": sorted(executed_callbacks),
            "callback_member_operations": sorted(callback_members),
            "unmigrated_operations": sorted(missing),
            "executable_closure_complete": not missing,
            "callback_identity_audited": False,
            "full_production_closure": False,
        }
        if strict_core and missing:
            raise RuntimeError(
                "Strict core execution closure incomplete: " + ", ".join(sorted(missing))
            )
    if strict_freshness and phase == "postflight":
        from quant.routine.cache_retention import prune_staged_publication_snapshots

        staged_view = current_publication()
        if staged_view is not None and staged_view.writable:
            pruning_started = monotonic()
            retention = prune_staged_publication_snapshots(
                staged_view.directory / staged_view.generation / "tree",
                pd.Timestamp(target_date).date(),
            )
            results["staged_snapshot_retention"] = retention
            timings["staged_retention_seconds"] = round(monotonic() - pruning_started, 3)
            if retention["status"] != "success":
                raise RuntimeError("Staged snapshot retention failed")
    validation_started = monotonic()
    result = validate_contract(
        target_date,
        refresh_scope,
        results,
        phase=phase,
        strict_freshness=strict_freshness,
    )
    results[f"dependency_{phase}"] = result
    timings["dependency_validation_seconds"] = round(monotonic() - validation_started, 3)
    unresolved = result.get("refresh_node_ids") or []
    if strict_freshness and (
        result.get("status") != "success" or unresolved
    ):
        failures = (result.get("freshness_audit") or {}).get("failures") or []
        details = ", ".join(
            f"{item.get('node_id')}={item.get('actual')}"
            for item in failures
        )
        if unresolved:
            details = "; ".join(
                part
                for part in (
                    details,
                    "unresolved=" + ",".join(str(value) for value in unresolved),
                )
                if part
            )
        raise RuntimeError(
            "每日依赖合同新鲜度门禁失败: " + (details or "unknown failure")
        )
    view = current_publication()
    if strict_freshness and phase == "postflight" and view is not None:
        commit_started = monotonic()
        store_factory().commit(view, result)
        timings["publication_commit_seconds"] = round(monotonic() - commit_started, 3)
        results["publication"] = {
            "status": "success", "generation": view.generation,
            "target_trade_date": target_date,
        }
        refreshed_basic = results.get("refresh_daily_basic") or {}
        if refreshed_basic.get("status") == "success":
            from quant.routine.daily_basic_refresh import acknowledge_daily_basic_change_dates

            acknowledge_daily_basic_change_dates(
                list(refreshed_basic.get("downstream_refresh_dates") or [])
            )
        refreshed_market = results.get("refresh_data") or {}
        if refreshed_market.get("status") == "success":
            from quant.routine.historical_integrity import acknowledge_backfill_change_dates

            acknowledge_backfill_change_dates(
                list(refreshed_market.get("historical_backfill_changed_dates") or [])
            )
    timings["postflight_seconds"] = round(monotonic() - gate_started, 3)
    return result
