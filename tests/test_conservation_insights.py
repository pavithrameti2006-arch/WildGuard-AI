from src import conservation_insights as ci


def test_scores_bounded_and_ranked(toy_grid):
    p = ci.compute_priority(toy_grid)
    assert p["priority_score"].between(0, 1).all()
    assert set(p["priority_tier"]) <= {"High", "Medium", "Low"}
    assert p["priority_score"].is_monotonic_decreasing


def test_sparse_stale_cell_outranks_well_sampled_cell(toy_grid):
    p = ci.compute_priority(toy_grid).set_index("cell_id")
    assert p.loc["a", "priority_score"] > p.loc["f", "priority_score"]
    assert "few records" in p.loc["a", "explanation"]


def test_weights_are_normalised_and_recorded(toy_grid):
    p = ci.compute_priority(toy_grid, {"sampling_gap": 2, "recency_gap": 2, "temporal_gap": 0,
                                       "incompleteness": 0, "richness_importance": 0})
    assert abs(sum(p.attrs["weights_used"].values()) - 1) < 1e-9


def test_works_without_year_columns(toy_grid):
    p = ci.compute_priority(toy_grid.drop(columns=["first_year", "last_year", "years_with_records"]))
    assert p["priority_score"].notna().all()


def test_cluster_helpers(toy_grid):
    g = toy_grid.assign(cluster=[0, 0, 1, 1, 2, 2])
    s = ci.cluster_priority_summary(ci.compute_priority(g))
    assert set(s["cluster"]) == {0, 1, 2}
    import pandas as pd
    summ = pd.DataFrame({"cluster": [0, 1], "mean_species_richness": [2, 50], "mean_observation_count": [3, 500]})
    labels = ci.cluster_labels(summ)
    assert "higher richness" in labels[1] and "lower richness" in labels[0]
