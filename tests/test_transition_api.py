from fastapi.testclient import TestClient
import json

import pandas as pd
import pytest

from quant.application.workspaces import transition
from quant.infrastructure.publication import PublicationError, PublicationView, publication_context
from quant.webapp.app import app
from quant.webapp import api, services


@pytest.fixture
def committed_transition(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(services, "WEB_WORKSPACE_SNAPSHOT_DIR", tmp_path / "data/workspace_snapshots")

    def unexpected_network(*args, **kwargs):
        pytest.fail("a published transition request must not load live inputs")

    monkeypatch.setattr(transition, "load_inputs", unexpected_network)
    monkeypatch.setattr(transition, "verified_calendar", unexpected_network)
    directory = tmp_path / "data/publications"
    generation = directory / "committed"
    generation.mkdir(parents=True)
    state = generation / "state.json"
    state.write_text(json.dumps({"status": "staging"}))
    args = (tmp_path, directory, generation.name, ("data/workspace_snapshots",))
    with publication_context(PublicationView(*args, writable=True)):
        for strategy in ("return", "win"):
            services._write_workspace_snapshot(
                "transition_daily_plan", "2026-11-20",
                {"strategy": strategy, "status": "needs_account", "signal_date": "2026-11-20",
                 "trade_date": "2026-11-23", "account": transition.get_account(tmp_path, strategy)},
                params={"strategy": strategy}, write_sql=False,
            )
        calendar = pd.to_datetime(["2026-11-19", "2026-11-20", "2026-11-23"])
        market = {"state": "transition", "issues": []}
        summary = [{"symbol": "300237.SZ", "date": "2026-11-20", "name": "Test",
                    "close": 12.0, "eligible": False}]
        history = pd.DataFrame({
            "symbol": ["300237.SZ", "300237.SZ"], "date": calendar[:2],
            "close": [10.0, 12.0], "continuous_close": [10.0, 12.0], "factor": [1.0, 1.0],
        })
        services._write_transition_inputs(summary, history, market, calendar, "2026-11-20", "2026-11-23")
    state.write_text(json.dumps({"status": "validated", "audit": {"target_trade_date": "2026-11-20"}}))
    with publication_context(PublicationView(*args)):
        yield state


def test_both_modes_read_published_plan_without_network(committed_transition):
    for strategy in ("return", "win"):
        plan = services.get_transition_daily_strategy(strategy, refresh=True)
        assert (plan["strategy"], plan["signal_date"], plan["trade_date"]) == (
            strategy, "2026-11-20", "2026-11-23",
        )


def test_account_change_uses_only_published_calendar_and_holding_history(committed_transition):
    body = {"revision": 0, "cash": 500, "positions": [
        {"symbol": "300237.SZ", "entry_date": "2026-11-19", "quantity": 100, "cost": 10},
    ]}
    account = services.save_transition_account("win", body)
    plan = services.get_transition_daily_strategy("win")
    assert plan["account"] == account
    assert plan["signal_date"] == "2026-11-20"
    assert plan["sells"][0]["trigger_date"] == "2026-11-20"
    assert services.get_transition_daily_strategy("return")["account"]["revision"] == 0


def test_missing_exact_plan_does_not_return_older_snapshot(committed_transition):
    committed_transition.write_text(json.dumps({
        "status": "validated", "audit": {"target_trade_date": "2026-11-23"},
    }))
    with pytest.raises(PublicationError, match="缺少当日已发布计划"):
        services.get_transition_daily_strategy("win")

def test_new_plan_api_variant_and_no_legacy_holding(monkeypatch):
 calls=[]
 monkeypatch.setattr(api,'get_transition_daily_strategy',lambda strategy,refresh:calls.append((strategy,refresh)) or {'strategy':strategy,'status':'needs_account'})
 c=TestClient(app)
 assert c.get('/api/transition/plan?strategy=win').json()['strategy']=='win'
 assert calls==[('win',False)]
 assert c.get('/api/transition/plan?strategy=invalid').status_code==422

def test_account_validates_finite_values_and_optimistic_revision(monkeypatch):
 def save(strategy,body):
  if body['revision']==0:raise ValueError('持仓记录已被其他页面更新')
  return dict(strategy=strategy,**body)
 monkeypatch.setattr(api,'save_transition_account',save);c=TestClient(app)
 assert c.put('/api/transition/account/return',json={'revision':0,'cash':1000000,'positions':[]}).status_code==409
 assert c.put('/api/transition/account/win',json={'revision':1,'cash':100,'positions':[]}).json()['strategy']=='win'
 assert c.put('/api/transition/account/win',json={'revision':1,'cash':-1,'positions':[]}).status_code==422
 assert c.put('/api/transition/account/win',json={'revision':1,'cash':100,'positions':[dict(symbol='002594',entry_date='2026-10-30',quantity=100,cost=10)]}).status_code==422
