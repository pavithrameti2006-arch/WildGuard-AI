import pandas as pd
import pytest


@pytest.fixture
def toy_grid():
    """Tiny hand-made grid table used ONLY to unit-test code (never shown in the app)."""
    return pd.DataFrame({
        "cell_id": ["a", "b", "c", "d", "e", "f"],
        "cell_lat": [10, 10.5, 11, 11.5, 12, 12.5], "cell_lon": [76, 76.5, 77, 77.5, 78, 78.5],
        "cell_size_deg": 0.5,
        "observation_count": [1, 2, 10, 50, 200, 1000], "species_richness": [1, 2, 6, 20, 40, 90],
        "years_with_records": [1, 1, 3, 8, 15, 25], "first_year": [2001, 2005, 2000, 2000, 2000, 2000],
        "last_year": [2003, 2006, 2015, 2022, 2025, 2025], "shannon_index": [0.0, 0.69, 1.5, 2.6, 3.2, 3.9],
    })
