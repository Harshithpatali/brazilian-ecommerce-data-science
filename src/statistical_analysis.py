from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from src.database.io import query_to_dataframe


RANDOM_SEED = 42
ALPHA = 0.05
ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_OUT = ROOT / "data" / "dashboard" / "statistical_results.json"


def _clean_groups(groups: list[np.ndarray]) -> list[np.ndarray]:
    cleaned = [np.asarray(group, dtype=float) for group in groups]
    cleaned = [group[np.isfinite(group)] for group in cleaned]
    return [group for group in cleaned if len(group) >= 2]


def eta_squared(groups: list[np.ndarray]) -> float:
    """Classical one-way ANOVA eta-squared."""
    groups = _clean_groups(groups)
    if len(groups) < 2:
        return np.nan
    values = np.concatenate(groups)
    grand_mean = values.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((values - grand_mean) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else np.nan


def omega_squared(groups: list[np.ndarray], f_statistic: float | None = None) -> float:
    """Less biased one-way ANOVA effect-size estimate."""
    groups = _clean_groups(groups)
    if len(groups) < 2:
        return np.nan
    values = np.concatenate(groups)
    k, n = len(groups), len(values)
    df_between, df_within = k - 1, n - k
    if df_within <= 0:
        return np.nan
    ms_within = sum(((g - g.mean()) ** 2).sum() for g in groups) / df_within
    ss_between = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups)
    return float(max(0.0, (ss_between - df_between * ms_within) / (ss_between + (n - k + 1) * ms_within)))


def _bootstrap_eta_squared_ci(
    groups: list[np.ndarray], n_bootstrap: int = 500, random_state: int = RANDOM_SEED
) -> dict:
    """Stratified-within-group bootstrap CI for eta-squared."""
    groups = _clean_groups(groups)
    if len(groups) < 2 or n_bootstrap < 50:
        return {"lower_95": None, "upper_95": None, "valid_replicates": 0}
    rng = np.random.default_rng(random_state)
    estimates = []
    for _ in range(n_bootstrap):
        sampled = [rng.choice(group, size=len(group), replace=True) for group in groups]
        estimate = eta_squared(sampled)
        if np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < 50:
        return {"lower_95": None, "upper_95": None, "valid_replicates": int(len(estimates))}
    return {
        "lower_95": float(np.quantile(estimates, 0.025)),
        "upper_95": float(np.quantile(estimates, 0.975)),
        "valid_replicates": int(len(estimates)),
    }


def _welch_anova(groups: list[np.ndarray]) -> dict:
    """Welch ANOVA, with a statsmodels fallback for older SciPy versions."""
    groups = _clean_groups(groups)
    try:
        result = stats.f_oneway(*groups, equal_var=False)
        return {"f_statistic": float(result.statistic), "p_value": float(result.pvalue)}
    except TypeError:
        try:
            from statsmodels.stats.oneway import anova_oneway
            result = anova_oneway(groups, use_var="unequal")
            return {"f_statistic": float(result.statistic), "p_value": float(result.pvalue)}
        except (ImportError, TypeError, ValueError, ZeroDivisionError):
            return {"f_statistic": None, "p_value": None, "status": "welch_anova_unavailable"}


def _welch_pairwise_holm(names: list[str], groups: list[np.ndarray]) -> list[dict]:
    """Pairwise Welch t-tests with Holm family-wise error control."""
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i], groups[j]
            test = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
            diff = float(a.mean() - b.mean())
            va, vb = a.var(ddof=1), b.var(ddof=1)
            se2 = va / len(a) + vb / len(b)
            se = float(np.sqrt(se2))
            numerator = se2**2
            denominator = (va / len(a))**2 / (len(a) - 1) + (vb / len(b))**2 / (len(b) - 1)
            dof = numerator / denominator if denominator > 0 else np.nan
            critical = stats.t.ppf(1 - ALPHA / 2, dof) if np.isfinite(dof) else np.nan
            rows.append({
                "group_a": names[i], "group_b": names[j],
                "mean_difference": diff, "t_statistic": float(test.statistic),
                "p_raw": float(test.pvalue),
                "ci_lower": float(diff - critical * se), "ci_upper": float(diff + critical * se),
            })
    if not rows:
        return rows
    order = np.argsort([row["p_raw"] for row in rows])
    adjusted = np.empty(len(rows), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[idx]["p_raw"]))
        adjusted[idx] = running
    for idx, row in enumerate(rows):
        row["p_holm"] = float(adjusted[idx])
        row["reject_holm"] = bool(adjusted[idx] < ALPHA)
    return rows


def one_way_anova(df: pd.DataFrame) -> dict:
    required = {"segment", "monetary"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ANOVA input is missing columns: {sorted(missing)}")
    work = df.dropna(subset=["segment", "monetary"]).copy()
    work["monetary"] = pd.to_numeric(work["monetary"], errors="coerce")
    work = work[np.isfinite(work["monetary"])].copy()
    work["log_monetary"] = np.log1p(work["monetary"].clip(lower=0))
    group_items = [
        (str(name), frame["log_monetary"].to_numpy(dtype=float))
        for name, frame in work.groupby("segment", observed=True)
    ]
    group_items = [(name, values) for name, values in group_items if len(values) >= 2]
    if len(group_items) < 2:
        raise ValueError("One-way ANOVA requires at least two segments with at least two observations each.")
    names, groups = zip(*group_items)
    names, groups = list(names), list(groups)

    statistic, p_value = stats.f_oneway(*groups)
    levene_stat, levene_p = stats.levene(*groups, center="median")
    effect = eta_squared(groups)
    omega = omega_squared(groups)
    effect_ci = _bootstrap_eta_squared_ci(groups)
    welch = _welch_anova(groups)

    unequal_variances = bool(levene_p < ALPHA)
    use_welch = unequal_variances and welch.get("p_value") is not None
    inference_stat = welch["f_statistic"] if use_welch else float(statistic)
    inference_p = welch["p_value"] if use_welch else float(p_value)

    tukey_table = None
    welch_pairs = None
    if unequal_variances:
        welch_pairs = _welch_pairwise_holm(names, groups)
        post_hoc_method = "pairwise Welch t-tests with Holm correction"
    else:
        tukey = pairwise_tukeyhsd(endog=work["log_monetary"], groups=work["segment"], alpha=ALPHA)
        tukey_table = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])
        for column in ["meandiff", "p-adj", "lower", "upper"]:
            tukey_table[column] = pd.to_numeric(tukey_table[column], errors="coerce")
        tukey_table["reject"] = tukey_table["reject"].astype(bool)
        post_hoc_method = "Tukey HSD"

    result = {
        "f_statistic": float(statistic), "p_value": float(p_value),
        "inference_f_statistic": float(inference_stat), "inference_p_value": float(inference_p),
        "inference_method": "Welch ANOVA" if use_welch else "classical one-way ANOVA",
        "welch_anova": welch, "eta_squared": float(effect),
        "eta_squared_bootstrap_ci95": effect_ci, "omega_squared": float(omega),
        "levene_statistic": float(levene_stat), "levene_p_value": float(levene_p),
        "variance_heterogeneity": unequal_variances, "post_hoc_method": post_hoc_method,
        "tukey": None if tukey_table is None else tukey_table.to_dict(orient="records"),
        "welch_pairwise_holm": welch_pairs,
        "null_conclusion": "Reject H0" if inference_p < ALPHA else "Fail to reject H0",
    }
    print("\n=== One-way ANOVA: customer segment and monetary value ===")
    print(f"Classical F={statistic:.6f}, p={p_value:.6g}; Welch F={welch['f_statistic']}, p={welch['p_value']}")
    print(f"Inference: {result['inference_method']} | {result['null_conclusion']}")
    print(f"eta-squared={effect:.6f}, omega-squared={omega:.6f}, Levene p={levene_p:.6g}")
    return result


def two_factor_anova(df: pd.DataFrame) -> dict:
    work = df.dropna(
        subset=["segment", "delivery_performance_group", "avg_review_score"]
    ).copy()
    work["segment"] = work["segment"].astype("category")
    work["delivery_performance_group"] = work["delivery_performance_group"].astype(
        "category"
    )

    model = ols(
        "avg_review_score ~ C(segment) * C(delivery_performance_group)",
        data=work,
    ).fit()
    table = anova_lm(model, typ=2)
    interaction_term = "C(segment):C(delivery_performance_group)"
    interaction_p = float(table.loc[interaction_term, "PR(>F)"])

    result = {
        "anova_table": table.reset_index(names="term").to_dict(orient="records"),
        "interaction_p_value": interaction_p,
        "interaction_significant": bool(interaction_p < ALPHA),
        "interaction_interpretation": (
            "Evidence of an interaction effect at alpha=0.05."
            if interaction_p < ALPHA
            else "No statistically significant interaction detected at alpha=0.05."
        ),
    }

    print("\n=== Two-factor ANOVA: segment x delivery performance -> review score ===")
    print(table)
    print("\nInteraction interpretation:")
    print(result["interaction_interpretation"])

    return result


def mean_ci(values: pd.Series, confidence: float = 0.95) -> tuple[float, float, float]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    mean = float(x.mean())
    se = float(stats.sem(x))
    margin = float(stats.t.ppf((1 + confidence) / 2, n - 1) * se) if n > 1 else np.nan
    return mean, mean - margin, mean + margin


def sampling_analysis(df: pd.DataFrame) -> dict:
    population = df.dropna(subset=["segment", "monetary"]).copy()
    population["monetary"] = population["monetary"].clip(lower=0)

    population_mean, _, _ = mean_ci(population["monetary"])
    n = min(1000, len(population))
    simple = population.sample(n=n, random_state=RANDOM_SEED)
    simple_mean, simple_low, simple_high = mean_ci(simple["monetary"])
    simple_abs_error = abs(simple_mean - population_mean)
    simple_relative_error = simple_abs_error / abs(population_mean)

    allocation = (
        population["segment"]
        .value_counts(normalize=True)
        .mul(n)
        .round()
        .astype(int)
    )
    proportions = population["segment"].value_counts(normalize=True)
    while allocation.sum() < n:
        allocation.loc[proportions.idxmax()] += 1
    while allocation.sum() > n:
        eligible = allocation[allocation > 1]
        allocation.loc[eligible.index[0]] -= 1

    stratified_parts = []
    for segment, target in allocation.items():
        frame = population[population["segment"] == segment]
        stratified_parts.append(
            frame.sample(n=min(int(target), len(frame)), random_state=RANDOM_SEED)
        )
    stratified = pd.concat(stratified_parts, ignore_index=True)

    pop_share = population["segment"].value_counts(normalize=True)
    sample_share = stratified["segment"].value_counts(normalize=True)
    weights = pop_share / sample_share
    weighted_mean = float(
        np.average(
            stratified["monetary"],
            weights=stratified["segment"].map(weights),
        )
    )

    result = {
        "population_size": int(len(population)),
        "sample_size": int(n),
        "population_mean": population_mean,
        "simple_random_sample": {
            "sample_mean": simple_mean,
            "ci_lower": simple_low,
            "ci_upper": simple_high,
            "absolute_error": float(simple_abs_error),
            "relative_error": float(simple_relative_error),
        },
        "stratified_sample": {
            "sample_size": int(len(stratified)),
            "sample_mean": float(stratified["monetary"].mean()),
            "weighted_mean": weighted_mean,
            "weighted_absolute_error": float(abs(weighted_mean - population_mean)),
            "allocation": {str(k): int(v) for k, v in allocation.sort_index().items()},
        },
    }

    print("\n=== Sampling analysis: simple random sample ===")
    print(f"Population size: {len(population):,}")
    print(f"Sample size:     {n:,}")
    print(f"Population mean: {population_mean:.4f}")
    print(f"Sample mean:     {simple_mean:.4f}")
    print(f"Sample 95% CI:   [{simple_low:.4f}, {simple_high:.4f}]")
    print(f"Absolute error:  {simple_abs_error:.4f}")
    print(f"Relative error:  {simple_relative_error:.4%}")

    print("\n=== Stratified sampling by RFM segment ===")
    print(f"Stratified sample size: {len(stratified):,}")
    print(f"Stratified sample mean: {stratified['monetary'].mean():.4f}")
    print(f"Weighted sample mean:   {weighted_mean:.4f}")
    print(f"Population mean:         {population_mean:.4f}")
    print(f"Weighted absolute error:{abs(weighted_mean - population_mean):.4f}")
    print("\nSegment allocation:")
    print(allocation.sort_index())

    return result


def run_analysis() -> dict:
    print("Loading statistical-analysis datasets from PostgreSQL...")
    anova_df = query_to_dataframe("SELECT * FROM analytics.customer_anova_dataset")
    sampling_df = query_to_dataframe("SELECT * FROM analytics.sampling_population")

    results = {
        "alpha": ALPHA,
        "random_seed": RANDOM_SEED,
        "one_way_anova": one_way_anova(anova_df),
        "two_factor_anova": two_factor_anova(anova_df),
        "sampling": sampling_analysis(sampling_df),
    }
    return results


def _json_safe(value):
    """Convert NumPy/Pandas scalars and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_dashboard_results(results: dict) -> Path:
    DASHBOARD_OUT.parent.mkdir(parents=True, exist_ok=True)
    safe_results = _json_safe(results)
    with DASHBOARD_OUT.open("w", encoding="utf-8") as handle:
        json.dump(safe_results, handle, indent=2, allow_nan=False)
    print(f"Wrote {DASHBOARD_OUT}")
    return DASHBOARD_OUT


def main() -> None:
    results = run_analysis()
    save_dashboard_results(results)


if __name__ == "__main__":
    main()
