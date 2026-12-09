import numpy as np
import pandas as pd
import pytest

from src.statistical_analysis import one_way_anova, omega_squared, eta_squared


def _balanced_equal_variance_frame(seed=7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "segment": np.repeat(["A", "B", "C"], 80),
        "monetary": np.concatenate([
            rng.normal(10, 2, 80),
            rng.normal(12, 2, 80),
            rng.normal(14, 2, 80),
        ]),
    })


def _heteroscedastic_frame(seed=9):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "segment": np.repeat(["A", "B", "C"], 120),
        "monetary": np.concatenate([
            rng.normal(10, 1, 120),
            rng.normal(12, 5, 120),
            rng.normal(14, 10, 120),
        ]),
    })


def test_one_way_anova_reports_effect_size_and_confidence_interval():
    result = one_way_anova(_balanced_equal_variance_frame())
    assert 0 <= result["eta_squared"] <= 1
    assert 0 <= result["omega_squared"] <= 1
    ci = result["eta_squared_bootstrap_ci95"]
    assert ci["valid_replicates"] >= 50
    assert ci["lower_95"] <= ci["upper_95"]
    assert result["post_hoc_method"] == "Tukey HSD"


def test_one_way_anova_switches_to_welch_and_holm_when_variances_differ():
    result = one_way_anova(_heteroscedastic_frame())
    assert result["variance_heterogeneity"] is True
    assert result["post_hoc_method"] == "pairwise Welch t-tests with Holm correction"
    assert result["welch_pairwise_holm"]
    assert all("p_holm" in row for row in result["welch_pairwise_holm"])


def test_anova_rejects_too_few_valid_groups():
    frame = pd.DataFrame({"segment": ["A", "A", "B"], "monetary": [10, 12, 11]})
    with pytest.raises(ValueError):
        one_way_anova(frame)


def test_effect_size_helpers_are_finite_for_two_groups():
    groups = [np.array([1., 2., 3.]), np.array([4., 5., 6.])]
    assert np.isfinite(eta_squared(groups))
    assert np.isfinite(omega_squared(groups))
