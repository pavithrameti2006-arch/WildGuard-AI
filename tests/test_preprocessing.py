from src import preprocessing as pp


def test_rename_map_prefers_species_over_scientific_name():
    m = pp.build_rename_map(["gbifID", "species", "scientificName", "decimalLatitude", "decimalLongitude"])
    assert m == {"species": "species", "decimalLatitude": "lat", "decimalLongitude": "lon"}


def test_rename_map_uses_scientific_name_when_species_missing():
    assert pp.build_rename_map(["ScientificName", "Latitude", "Longitude"])["ScientificName"] == "species"


def test_detect_separator(tmp_path):
    f = tmp_path / "a.tsv"; f.write_text("a\tb\tc\n1\t2\t3\n")
    g = tmp_path / "b.csv"; g.write_text("a,b,c\n1,2,3\n")
    assert pp.detect_separator(f) == "\t" and pp.detect_separator(g) == ","


def test_grid_math():
    assert pp.grid_index(10.74, 0.5) == 21
    assert pp.grid_index(-0.1, 0.5) == -1          # floor, not truncation
    assert pp.cell_center(21, 0.5) == 10.75
    assert pp.make_cell_id(10.74, 76.2, 0.5) == "21_152"


def test_valid_coordinate():
    assert pp.is_valid_coordinate(12.9, 77.5)
    assert not pp.is_valid_coordinate(0, 0)
    assert not pp.is_valid_coordinate(95, 10)
    assert not pp.is_valid_coordinate(float("nan"), 10)
    assert not pp.is_valid_coordinate("x", 10)
