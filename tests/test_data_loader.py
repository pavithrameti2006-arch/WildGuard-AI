import json
import pandas as pd
from config import settings
from src import data_loader as dl


def test_save_upload_keeps_bytes_and_never_overwrites(tmp_path):
    a = dl.save_upload(b"x,y\n1,2\n", "my data.csv", tmp_path)
    b = dl.save_upload(b"other", "my data.csv", tmp_path)
    assert a.read_bytes() == b"x,y\n1,2\n" and a != b and b.exists()


def test_read_tabular_tsv_with_quotes(tmp_path):
    f = tmp_path / "g.tsv"
    f.write_text('species\tlat\tlon\nPanthera "tigris"\t10\t70\n')
    df = dl.read_tabular(f)
    assert len(df) == 1 and df.loc[0, "lat"] == 10


def test_excel_converted_to_csv_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_PROCESSED", tmp_path)
    x = tmp_path / "o.xlsx"
    pd.DataFrame({"species": ["A"], "lat": [1.0], "lon": [2.0]}).to_excel(x, index=False)
    out = dl.prepare_for_spark(x)
    assert out.suffix == ".csv" and x.exists() and len(pd.read_csv(out)) == 1


class _Resp:
    def __init__(self, payload): self.payload = payload
    def raise_for_status(self): pass
    def json(self): return self.payload


class _FakeHttp:
    """Stands in for the GBIF API in tests only."""
    def __init__(self): self.calls = []
    def get(self, url, params, timeout):
        self.calls.append(dict(params) if False else params)
        recs = [{"key": i, "species": "S", "decimalLatitude": 10.0, "decimalLongitude": 70.0, "year": 2020,
                 "license": "http://creativecommons.org/publicdomain/zero/1.0/"} for i in range(3)]
        return _Resp({"results": recs, "endOfRecords": True})


def test_fetch_gbif_builds_query_and_writes_raw_and_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_RAW", tmp_path)
    http = _FakeHttp()
    out = dl.fetch_gbif("IN", 359, 2020, 2021, 100, session=http)
    assert len(http.calls) == 2                                   # one request per year slice
    flat = http.calls[0]
    assert ("license", "CC0_1_0") in flat and ("hasCoordinate", "true") in flat and ("year", 2020) in flat
    assert len(pd.read_csv(out)) == 6
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["records"] == 6 and meta["query"]["taxonKey"] == 359
