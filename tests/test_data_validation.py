import pandas as pd
from src import data_validation as dv


def test_validate_counts_problems():
    df = pd.DataFrame({
        "species": ["A", "A", "B", None, "C", "D"],
        "decimalLatitude": [10, 10, 11, 12, 95, 0], "decimalLongitude": [70, 70, 71, 72, 73, 0],
        "year": [2000, 2000, 2001, 2002, 2003, 2004]})
    r = dv.validate(df)
    assert r["is_valid"]
    assert r["missing_species"] == 1 and r["duplicate_rows"] == 1
    assert r["out_of_range_coordinates"] == 1 and r["zero_zero_coordinates"] == 1
    assert r["usable_rows_estimate"] == 3          # A, A, B (C out of range, D 0/0, None species)
    assert (r["year_min"], r["year_max"]) == (2000, 2004)


def test_validate_missing_required_columns():
    r = dv.validate(pd.DataFrame({"foo": [1], "bar": [2]}))
    assert not r["is_valid"] and set(r["missing_required"]) == {"species", "lat", "lon"}
