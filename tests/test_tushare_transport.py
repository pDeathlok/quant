from types import SimpleNamespace

import pytest

from quant.data import tushare_fetcher


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("http://api.waditu.com/dataapi", "https://api.waditu.com/dataapi"),
        ("https://api.waditu.com/dataapi", "https://api.waditu.com/dataapi"),
        ("http://custom.example/dataapi", "http://custom.example/dataapi"),
    ],
)
def test_tushare_fetcher_upgrades_only_legacy_default(monkeypatch, tmp_path, configured, expected):
    client = SimpleNamespace(_DataApi__http_url=configured)
    monkeypatch.setattr(tushare_fetcher.ts, "pro_api", lambda token: client)
    monkeypatch.setenv("MARKET_DATA_BACKEND", "file")
    fetcher = tushare_fetcher.TushareDataFetcher(token="test", cache_dir=tmp_path)
    assert fetcher.pro._DataApi__http_url == expected
