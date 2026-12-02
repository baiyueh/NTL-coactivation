"""Scientific analyses of city coactivation networks.

Functional and physical comparisons, distance decay, the common form of the
networks, link persistence, selection and seasonal tests, uncertainty and the
analysis tables. Run ``python analysis.py --help``.
"""

from __future__ import annotations
import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import atanh
from pathlib import Path
import warnings
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import brentq, minimize
from scipy.spatial.distance import pdist
from scipy.stats import poisson
import statsmodels.api as sm
from pipeline import (
    DATA,
    RESULTS,
    WINDOWS,
    activation,
    residual_changes,
    binary_rmi_matrix,
    mdl_reconstruct,
    select_mdl,
    build_city_radiance_panel,
    read_city_monthly,
    read_values,
    write_values,
)

PREPARED = DATA / "prepared"
SEEDS = {
    family: dict(zip(group.key, map(int, group.seed)))
    for family, group in pd.read_csv(
        DATA / "prepared/analysis_seeds.csv", keep_default_na=False
    ).groupby("family")
}
FIXED_TRAJECTORY_LEVEL_COUNT = 5
FIXED_TRAJECTORY_CHANGE_COUNT = 4
PREORIGIN_LEVEL_COUNT = 5
PREORIGIN_CHANGE_COUNT = 4
_CLIP = 0.999999
PHYSICAL_HISTORY_COLUMNS = (
    "physical_prior__glc_capped_log_stock",
    "physical_prior__glc_capped_log_slope",
    "physical_prior__glc_capped_log_change_sd",
)
BASE_MATCH_COLUMNS = (
    "initial_outcome",
    "mean_ntl",
    "ntl_trend_monthly",
    "ntl_delta_sd",
    "ntl_seasonal_amplitude",
    "observed_coverage",
    "centre_distance_km",
    "clipped_area_m2",
)


def prepared(name):
    path = PREPARED / name
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def functional_country_effects(city_effects=None, catalogue=None):
    """Median city effects within countries, for edges and components."""
    if city_effects is None:
        city_effects = prepared("functional_city_effects.parquet")
    if catalogue is None:
        catalogue = pd.read_parquet(DATA / "spatial/study_areas.parquet")
    joined = city_effects.merge(
        catalogue[["city_id", "country_iso3"]], on="city_id", validate="many_to_one"
    )
    return (
        joined.groupby(["country_iso3", "relation_type"], as_index=False)
        .city_effect.median()
        .rename(columns={"city_effect": "difference"})
    )


def physical_country_effects(frame):
    """Country medians over countries observed at every origin year."""
    if "status" in frame:
        frame = frame[frame.status.eq("ok")]
    return aggregate_repeated_origin_effects(
        frame,
        effect_column="city_effect",
        expected_origins=sorted(frame.origin_year.unique()),
        draws=1,
    ).country_effects


def distance_penalties(covariates):
    """City doubling-distance ratios and regional median/IQR summaries."""
    cities = covariates.assign(doubling_ratio=2.0 ** (-covariates.alpha))
    regions = (
        cities.groupby("world_region")
        .doubling_ratio.agg(
            n="size",
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    return cities, regions


def radiance_states(metadata, nodes):
    """Participation, reach and median cell radiance of every network."""
    states = (
        metadata[metadata.status.str.startswith("valid")]
        .sort_values(["city_id", "window_index"])
        .copy()
    )
    medians = nodes.groupby("network_id").mean_ntl.median()
    states["median_ntl"] = states.network_id.map(medians)
    return states[
        ["city_id", "window_index", "participation", "reach", "n_edges", "median_ntl"]
    ]


def selection_summary(panel):
    """Summary of the selection comparison on the common 139 cities."""
    return {
        "cities": len(panel),
        **{
            name: {"median_reach": round(float(panel[name + "_reach"].median()), 4)}
            for name in ["rmi", "plugin_mi"]
        },
    }


def functional_positive_fraction(levels):
    """Fraction of countries with a positive median excess in the latest window."""
    latest = levels[levels.window_index.eq(10) & levels.relation_type.eq("edge")]
    country = latest.groupby("country_iso3").difference.median()
    return float(country.gt(0).mean())


def regional_regressions(covariates):
    """Distance-exponent regression with country-clustered standard errors."""
    common = covariates[covariates.world_region.ne("Australia and New Zealand")]
    return pd.DataFrame(
        [
            dict(model="observation_and_region", **row)
            for row in fit_regional_model(
                common, ["log_radiance", "log_nodes", "log_scale"], True, True
            )
        ]
    )


def stable_seed(seed, *parts):
    """Recorded seed of a matching step, or one derived from its key."""
    key = "|".join(map(str, (seed, *parts)))
    recorded = SEEDS["matching"].get(key)
    if recorded is not None:
        return recorded
    return int(np.random.SeedSequence(list(key.encode())).generate_state(1)[0])


# Country aggregation and uncertainty ----------------------------------------
def country_block_bootstrap(
    city_effects: pd.DataFrame,
    *,
    effect_column: str,
    country_column: str = "country_iso3",
    draws: int = 2000,
    seed: int = 20260822,
) -> dict[str, float | int]:
    """Bootstrap countries, then take an equal-country median city effect."""

    frame = city_effects[[country_column, effect_column]].copy()
    frame[effect_column] = pd.to_numeric(frame[effect_column], errors="coerce")
    frame = frame.dropna()
    countries = frame[country_column].astype(str).unique()
    if len(countries) < 2:
        return {
            "country_count": int(len(countries)),
            "estimate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }
    country_effect = frame.groupby(country_column)[effect_column].median()
    estimate = float(country_effect.median())
    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(draws), dtype=float)
    values = country_effect.to_numpy(dtype=float)
    for draw in range(int(draws)):
        samples[draw] = float(
            np.median(rng.choice(values, size=len(values), replace=True))
        )
    return {
        "country_count": int(len(values)),
        "estimate": estimate,
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "positive_country_share": float(np.mean(values > 0.0)),
    }


@dataclass(frozen=True)
class RepeatedOriginAggregation:
    """Country-blocked summaries for overlapping forecast origins."""

    origin_summary: pd.DataFrame
    country_origin_effects: pd.DataFrame
    country_effects: pd.DataFrame
    pooled: dict[str, object]


def _configured_years(years: Sequence[int]) -> tuple[int, ...]:
    configured = tuple(int(year) for year in years)
    return configured


def aggregate_repeated_origin_effects(
    city_effects: pd.DataFrame,
    *,
    effect_column: str,
    origin_column: str = "origin_year",
    country_column: str = "country_iso3",
    city_column: str = "city_id",
    expected_origins: Sequence[int] | None = None,
    draws: int = 2000,
    seed: int = 20260829,
) -> RepeatedOriginAggregation:
    """Country effects pooled over origin years, with a bootstrap over countries.

    City effects are reduced to one median per country and origin, then to
    one median per country over origins.
    """

    required = {country_column, city_column, origin_column, effect_column}
    work = city_effects.loc[:, list(required)].copy()
    work[country_column] = work[country_column].astype("string")
    work[city_column] = work[city_column].astype("string")
    work[origin_column] = pd.to_numeric(work[origin_column], errors="coerce")
    work[effect_column] = pd.to_numeric(work[effect_column], errors="coerce")
    work = work.dropna(
        subset=[country_column, city_column, origin_column, effect_column]
    )
    work[origin_column] = work[origin_column].astype(int)
    if work.duplicated([country_column, city_column, origin_column]).any():
        raise ValueError(
            "city-origin effects must be unique by country, city, and origin"
        )

    origins = (
        _configured_years(expected_origins)
        if expected_origins is not None
        else tuple(sorted(work[origin_column].unique().tolist()))
    )
    work = work.loc[work[origin_column].isin(origins)].copy()
    origin_records: list[dict[str, object]] = []
    for position, origin in enumerate(origins):
        subset = work.loc[work[origin_column].eq(origin)]
        bootstrap = country_block_bootstrap(
            subset,
            effect_column=effect_column,
            country_column=country_column,
            draws=int(draws),
            seed=int(seed) + position * 1009,
        )
        origin_records.append(
            {
                origin_column: int(origin),
                "city_count": int(subset[city_column].nunique()),
                **bootstrap,
            }
        )
    origin_summary = pd.DataFrame.from_records(origin_records)

    country_origin = (
        work.groupby([country_column, origin_column], as_index=False)
        .agg(
            country_origin_effect=(effect_column, "median"),
            city_count=(city_column, "nunique"),
        )
        .sort_values([country_column, origin_column])
        .reset_index(drop=True)
    )
    origin_counts = country_origin.groupby(country_column)[origin_column].nunique()
    eligible_countries = origin_counts.index[
        origin_counts.eq(len(origins))
    ]
    eligible = country_origin.loc[
        country_origin[country_column].isin(eligible_countries)
    ].copy()
    country_effects = (
        eligible.groupby(country_column, as_index=False)
        .agg(
            country_repeated_origin_effect=("country_origin_effect", "median"),
            origin_count=(origin_column, "nunique"),
            city_origin_count=("city_count", "sum"),
        )
        .sort_values(country_column)
        .reset_index(drop=True)
    )
    bootstrap = country_block_bootstrap(
        country_effects,
        effect_column="country_repeated_origin_effect",
        country_column=country_column,
        draws=int(draws),
        seed=int(seed) + 7919,
    )
    pooled: dict[str, object] = {
        **bootstrap,
        "origin_count": int(len(origins)),
        "expected_origins": [int(origin) for origin in origins],
        "complete_country_count": int(len(country_effects)),
    }
    return RepeatedOriginAggregation(
        origin_summary=origin_summary,
        country_origin_effects=country_origin,
        country_effects=country_effects,
        pooled=pooled,
    )


def recorded_bootstrap_rng(family, contrast, seed):
    """Resume the recorded random stream at the start of a contrast."""
    states = pd.read_csv(PREPARED / "bootstrap_random_states.csv", dtype=str)
    row = states[states.family.eq(family) & states.contrast.eq(contrast)].iloc[0]
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = dict(
        bit_generator="PCG64",
        state=dict(state=int(row.state), inc=int(row.inc)),
        has_uint32=int(row.has_uint32),
        uinteger=int(row.uinteger),
    )
    return rng


def country_cluster_interval(
    values, countries, *, stat=np.median, draws=2000, seed=20260923, rng=None
):
    """Bootstrap over countries, keeping all cities of each sampled country."""
    x = np.asarray(values)
    countries = np.asarray(countries)
    good = np.isfinite(x).all(axis=1) if x.ndim > 1 else np.isfinite(x)
    x = x[good]
    countries = countries[good]
    groups = [np.flatnonzero(countries == c) for c in np.unique(countries)]
    rng = np.random.default_rng(seed) if rng is None else rng
    samples = []
    for _ in range(draws):
        ids = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        samples.append(float(stat(x[ids])))
    return dict(
        estimate=float(stat(x)),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        cities=len(x),
        countries=len(groups),
    )


# OSM composition and matching -----------------------------------------------
def _cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(left), np.nan, dtype=float),
        where=denominator > 0.0,
    )


def _quantile_codes(values: np.ndarray, bins: int) -> np.ndarray:
    if len(values) == 0:
        return np.asarray([], dtype=int)
    ranked = pd.Series(values).rank(method="average", pct=True).fillna(0.0)
    return np.minimum((ranked.to_numpy() * int(bins)).astype(int), int(bins) - 1)


def validate_functional_edges(
    *,
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    composition: pd.DataFrame,
    brightness_bins: int,
    distance_bins: int,
    matched_nonedges_per_edge: int,
    seed: int,
    maximum_candidate_nonedges_per_city: int = 200_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare functional similarity to matched nonedges within the same city."""

    rng = np.random.default_rng(int(seed))
    category_columns = sorted(
        column for column in composition if column.startswith("poi__")
    )
    effect_columns = ["city_id", "relation_type", "city_effect", "matched_pair_count"]
    if not category_columns:
        return pd.DataFrame(columns=effect_columns), pd.DataFrame()
    match_records: list[dict[str, object]] = []
    for city_id, city_edges in edges.groupby("city_id", sort=True):
        city_nodes = nodes.loc[nodes["city_id"].astype(str).eq(str(city_id))].copy()
        if len(city_nodes) < 3:
            continue
        city_nodes = city_nodes.drop_duplicates("cell_id").reset_index(drop=True)
        node_index = {
            str(value): index for index, value in enumerate(city_nodes["cell_id"])
        }
        comp = composition.loc[
            composition["city_id"].astype(str).eq(str(city_id))
        ].set_index("cell_id")
        comp = comp.reindex(city_nodes["cell_id"].astype(str))
        matrix = comp[category_columns].fillna(0.0).to_numpy(dtype=float)
        poi_total = (
            comp.get("poi_total", pd.Series(0.0, index=comp.index))
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        brightness_column = next(
            (
                column
                for column in ("mean_ntl", "mean_intensity", "node_intensity")
                if column in city_nodes
            ),
            None,
        )
        brightness = (
            pd.to_numeric(city_nodes[brightness_column], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if brightness_column
            else np.zeros(len(city_nodes), dtype=float)
        )
        if {"x_km", "y_km"}.issubset(city_nodes.columns):
            coordinates = (
                city_nodes[["x_km", "y_km"]]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=float)
            )
        else:
            coordinates = np.full((len(city_nodes), 2), np.nan)
        actual: set[tuple[int, int]] = set()
        for row in city_edges.itertuples(index=False):
            if str(row.source) in node_index and str(row.target) in node_index:
                pair = tuple(
                    sorted((node_index[str(row.source)], node_index[str(row.target)]))
                )
                if pair[0] != pair[1]:
                    actual.add(pair)
        if not actual:
            continue
        upper = np.column_stack(np.triu_indices(len(city_nodes), k=1))
        if len(upper) > int(maximum_candidate_nonedges_per_city):
            selection = rng.choice(
                len(upper), size=int(maximum_candidate_nonedges_per_city), replace=False
            )
            upper = upper[selection]
        candidates = [
            tuple(value) for value in upper.tolist() if tuple(value) not in actual
        ]
        if not candidates:
            continue
        all_pairs = np.asarray([*sorted(actual), *candidates], dtype=int)
        distance = np.linalg.norm(
            coordinates[all_pairs[:, 0]] - coordinates[all_pairs[:, 1]], axis=1
        )
        mean_brightness = (
            brightness[all_pairs[:, 0]] + brightness[all_pairs[:, 1]]
        ) / 2.0
        coverage = (poi_total[all_pairs[:, 0]] + poi_total[all_pairs[:, 1]]) / 2.0
        codes = np.column_stack(
            [
                _quantile_codes(distance, int(distance_bins)),
                _quantile_codes(mean_brightness, int(brightness_bins)),
                _quantile_codes(coverage, int(brightness_bins)),
            ]
        )
        similarity = _cosine_rows(matrix[all_pairs[:, 0]], matrix[all_pairs[:, 1]])
        actual_count = len(actual)
        graph = nx.Graph()
        graph.add_nodes_from(range(len(city_nodes)))
        graph.add_edges_from(actual)
        component_label: dict[int, int] = {}
        for component_id, component in enumerate(nx.connected_components(graph)):
            for node in component:
                component_label[int(node)] = int(component_id)
        same_component = np.asarray(
            [
                component_label[int(left)] == component_label[int(right)]
                and graph.degree[int(left)] > 0
                and graph.degree[int(right)] > 0
                for left, right in all_pairs
            ],
            dtype=bool,
        )

        def append_matches(
            relation_type: str,
            treated_offsets: np.ndarray,
            control_offsets: np.ndarray,
        ) -> None:
            if len(treated_offsets) == 0 or len(control_offsets) == 0:
                return
            maximum_treated = max(actual_count * 5, 100)
            if len(treated_offsets) > maximum_treated:
                treated_offsets = rng.choice(
                    treated_offsets, size=maximum_treated, replace=False
                )
            control_by_code: dict[tuple[int, int, int], list[int]] = {}
            for offset in control_offsets:
                if np.isfinite(similarity[int(offset)]):
                    control_by_code.setdefault(tuple(codes[int(offset)]), []).append(
                        int(offset)
                    )
            for treated_offset in treated_offsets:
                treated_offset = int(treated_offset)
                treated_similarity = float(similarity[treated_offset])
                if not np.isfinite(treated_similarity):
                    continue
                pool = control_by_code.get(tuple(codes[treated_offset]), [])
                if not pool:
                    continue
                chosen = rng.choice(
                    pool,
                    size=min(int(matched_nonedges_per_edge), len(pool)),
                    replace=False,
                )
                pair = all_pairs[treated_offset]
                for control_offset in np.atleast_1d(chosen):
                    control_offset = int(control_offset)
                    control = all_pairs[control_offset]
                    control_similarity = float(similarity[control_offset])
                    match_records.append(
                        {
                            "relation_type": relation_type,
                            "city_id": str(city_id),
                            "connected_source": str(
                                city_nodes.iloc[pair[0]]["cell_id"]
                            ),
                            "connected_target": str(
                                city_nodes.iloc[pair[1]]["cell_id"]
                            ),
                            "matched_source": str(
                                city_nodes.iloc[control[0]]["cell_id"]
                            ),
                            "matched_target": str(
                                city_nodes.iloc[control[1]]["cell_id"]
                            ),
                            "connected_similarity": treated_similarity,
                            "matched_similarity": control_similarity,
                            "difference": treated_similarity - control_similarity,
                            "distance_bin": int(codes[treated_offset, 0]),
                            "brightness_bin": int(codes[treated_offset, 1]),
                            "coverage_bin": int(codes[treated_offset, 2]),
                        }
                    )

        append_matches(
            "edge",
            np.arange(actual_count, dtype=int),
            np.arange(actual_count, len(all_pairs), dtype=int),
        )
        append_matches(
            "component",
            np.flatnonzero(same_component),
            np.flatnonzero(~same_component),
        )
    matches = pd.DataFrame.from_records(match_records)
    if matches.empty:
        return pd.DataFrame(columns=effect_columns), matches
    city_effects = matches.groupby(["city_id", "relation_type"], as_index=False).agg(
        city_effect=("difference", "mean"), matched_pair_count=("difference", "size")
    )
    return city_effects, matches


# Later physical development and prior coherence -------------------------------
@dataclass(frozen=True)
class EndpointMatchSettings:
    controls_per_orientation: int = 5
    distance_caliper_city_median_fraction: float = 0.10
    maximum_candidates_per_endpoint: int = 5000
    seed: int = 20260822
    minimum_trajectory_overlap: int = 4


def validate_prospective_timing(
    network_end: str | pd.Timestamp,
    outcome_start: str | pd.Timestamp,
) -> None:
    """Check that the outcome period starts after the network window."""

    network = pd.Timestamp(network_end).to_period("M").to_timestamp("M")
    outcome = pd.Timestamp(outcome_start).to_period("M").to_timestamp()
    if outcome <= network:
        raise ValueError(
            f"future outcome starts {outcome.date()} but network ends {network.date()}"
        )


def annual_increments(
    levels: np.ndarray,
    *,
    log1p: bool = True,
    remove_city_year_mean: bool = True,
) -> np.ndarray:
    """Annual log changes of each cell, centred on the city mean of each year."""

    values = np.asarray(levels, dtype=float)
    if log1p:
        values = np.log1p(np.clip(values, 0.0, None))
    increments = np.diff(values, axis=1)
    if remove_city_year_mean:
        means = np.nanmean(increments, axis=0, keepdims=True)
        increments = increments - means
    return increments


def trajectory_similarity(
    left: np.ndarray,
    right: np.ndarray,
    *,
    statistic: str,
    minimum_overlap: int = 4,
) -> float:
    """Fisher-transformed correlation of two later trajectories."""

    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < int(minimum_overlap):
        return np.nan
    x, y = x[valid], y[valid]
    if np.std(x, ddof=0) <= 1e-12 or np.std(y, ddof=0) <= 1e-12:
        return np.nan
    if statistic == "pearson_fisher_z":
        correlation = float(np.corrcoef(x, y)[0, 1])
        return float(atanh(np.clip(correlation, -0.999999, 0.999999)))
    raise ValueError(f"unsupported trajectory similarity: {statistic}")


def _numeric_match_matrix(
    nodes: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    available = [column for column in columns if column in nodes.columns]
    if not available:
        return np.empty((len(nodes), 0), dtype=float), []
    frame = nodes.loc[:, available].apply(pd.to_numeric, errors="coerce")
    for column in available:
        median = frame[column].median()
        frame[column] = frame[column].fillna(0.0 if not np.isfinite(median) else median)
    values = frame.to_numpy(dtype=float)
    centre = np.median(values, axis=0)
    scale = np.quantile(values, 0.75, axis=0) - np.quantile(values, 0.25, axis=0)
    scale = np.where(scale > 1e-12, scale, np.std(values, axis=0, ddof=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (values - centre) / scale, available


def _candidate_feature_distance(
    standardized: np.ndarray,
    reference: int,
    candidates: np.ndarray,
) -> np.ndarray:
    if standardized.shape[1] == 0:
        return np.zeros(len(candidates), dtype=float)
    difference = standardized[candidates] - standardized[int(reference)]
    return np.sqrt(np.sum(np.square(difference), axis=1))


def _pair_features(values, left, right, *, distance_km, match_columns):
    """Mean and absolute difference of the matching covariates of a pair."""
    a, b = values[left], values[right]
    mean = np.nanmean(np.stack([a, b]), axis=0)
    difference = np.where(np.isfinite(a) & np.isfinite(b), np.abs(a - b), np.nan)
    result = {"distance_km": float(distance_km)}
    for position, column in enumerate(match_columns):
        result[f"pair_mean__{column}"] = float(mean[position])
        result[f"pair_absdiff__{column}"] = float(difference[position])
    return result


def endpoint_anchored_pair_table(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    trajectories: Mapping[str, np.ndarray],
    *,
    match_columns: Sequence[str],
    statistic: str,
    settings: EndpointMatchSettings,
) -> pd.DataFrame:
    """Linked pairs and matched unlinked controls, fixing one endpoint at a time.

    Controls are matched only on covariates from before the origin year.
    """

    work = nodes.drop_duplicates("cell_id").copy().reset_index(drop=True)
    work["cell_id"] = work["cell_id"].astype(str)
    coordinates = (
        work[["x_km", "y_km"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )
    if not np.isfinite(coordinates).all():
        raise ValueError("endpoint matching requires finite node coordinates")
    index = {cell: position for position, cell in enumerate(work["cell_id"])}
    selected: list[tuple[int, int]] = []
    selected_keys = set()
    for source, target in zip(edges["source"], edges["target"], strict=True):
        left, right = index.get(str(source)), index.get(str(target))
        if left is None or right is None or left == right:
            continue
        pair = (min(left, right), max(left, right))
        if pair not in selected_keys:
            selected.append(pair)
            selected_keys.add(pair)
    if not selected:
        return pd.DataFrame()
    graph = nx.Graph()
    graph.add_nodes_from(range(len(work)))
    graph.add_edges_from(selected)
    candidate_pair_distances = []
    for i in range(len(work)):
        if i + 1 < len(work):
            candidate_pair_distances.extend(
                np.linalg.norm(coordinates[i + 1 :] - coordinates[i], axis=1).tolist()
            )
    city_median_distance = float(np.median(candidate_pair_distances))
    caliper = max(
        city_median_distance * float(settings.distance_caliper_city_median_fraction),
        1e-9,
    )
    standardized, available_match_columns = _numeric_match_matrix(work, match_columns)
    raw_match_values = (
        work[available_match_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(float)
    )
    cell_ids = work.cell_id.to_numpy()
    similarities = {}

    def similarity(left, right):
        key = (left, right)
        if key not in similarities:
            similarities[key] = trajectory_similarity(
                trajectories[cell_ids[left]],
                trajectories[cell_ids[right]],
                statistic=statistic,
                minimum_overlap=int(settings.minimum_trajectory_overlap),
            )
        return similarities[key]

    rng = np.random.default_rng(int(settings.seed))
    rows: list[dict[str, object]] = []
    all_nodes = np.arange(len(work), dtype=int)
    for edge_number, (left, right) in enumerate(selected):
        edge_id = f"e{edge_number:07d}"
        for orientation, (anchor, partner) in enumerate(((left, right), (right, left))):
            anchor_id, partner_id = (
                cell_ids[anchor],
                cell_ids[partner],
            )
            if anchor_id not in trajectories or partner_id not in trajectories:
                continue
            edge_distance = float(
                np.linalg.norm(coordinates[anchor] - coordinates[partner])
            )
            excluded = set(graph.neighbors(anchor)) | {anchor}
            candidates = np.asarray(
                [value for value in all_nodes if value not in excluded], dtype=int
            )
            if not len(candidates):
                continue
            candidate_distance = np.linalg.norm(
                coordinates[candidates] - coordinates[anchor], axis=1
            )
            candidates = candidates[
                np.abs(candidate_distance - edge_distance) <= caliper
            ]
            if not len(candidates):
                continue
            if len(candidates) > int(settings.maximum_candidates_per_endpoint):
                candidates = np.sort(
                    rng.choice(
                        candidates,
                        size=int(settings.maximum_candidates_per_endpoint),
                        replace=False,
                    )
                )
            score = _candidate_feature_distance(standardized, partner, candidates)
            candidate_distance = np.linalg.norm(
                coordinates[candidates] - coordinates[anchor], axis=1
            )
            score = score + np.abs(candidate_distance - edge_distance) / caliper
            order = np.lexsort((candidates, score))
            controls = candidates[order[: int(settings.controls_per_orientation)]]
            if not len(controls):
                continue
            match_set = f"{edge_id}__o{orientation}"
            edge_similarity = similarity(anchor, partner)
            if not np.isfinite(edge_similarity):
                continue
            edge_record: dict[str, object] = {
                "edge_id": edge_id,
                "match_set_id": match_set,
                "orientation": orientation,
                "anchor": anchor_id,
                "target": partner_id,
                "is_edge": 1,
                "future_similarity": edge_similarity,
                "match_distance": 0.0,
            }
            edge_record.update(
                _pair_features(
                    raw_match_values,
                    anchor,
                    partner,
                    distance_km=edge_distance,
                    match_columns=available_match_columns,
                )
            )
            rows.append(edge_record)
            for rank, control in enumerate(controls):
                control_id = cell_ids[int(control)]
                if control_id not in trajectories:
                    continue
                control_similarity = similarity(anchor, int(control))
                if not np.isfinite(control_similarity):
                    continue
                distance = float(
                    np.linalg.norm(coordinates[anchor] - coordinates[control])
                )
                record: dict[str, object] = {
                    "edge_id": edge_id,
                    "match_set_id": match_set,
                    "orientation": orientation,
                    "anchor": anchor_id,
                    "target": control_id,
                    "is_edge": 0,
                    "future_similarity": control_similarity,
                    "control_rank": rank,
                    "match_distance": float(score[order[rank]]),
                }
                record.update(
                    _pair_features(
                        raw_match_values,
                        anchor,
                        int(control),
                        distance_km=distance,
                        match_columns=available_match_columns,
                    )
                )
                rows.append(record)
    result = pd.DataFrame.from_records(rows)
    if result.empty:
        return result
    complete_sets = result.groupby("match_set_id")["is_edge"].agg(["sum", "count"])
    complete = complete_sets.index[
        (complete_sets["sum"] == 1) & (complete_sets["count"] >= 2)
    ]
    return result.loc[result["match_set_id"].isin(complete)].reset_index(drop=True)


def summarize_endpoint_contrasts(
    pair_table: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Reduce matched rows to undirected edge contrasts and one city effect."""

    orientation_rows: list[dict[str, object]] = []
    for match_set, group in pair_table.groupby("match_set_id", sort=False):
        edge = group.loc[group["is_edge"].eq(1), "future_similarity"]
        controls = group.loc[group["is_edge"].eq(0), "future_similarity"]
        if len(edge) != 1 or controls.empty:
            continue
        orientation_rows.append(
            {
                "match_set_id": match_set,
                "edge_id": str(group["edge_id"].iloc[0]),
                "orientation_contrast": float(edge.iloc[0] - controls.mean()),
                "control_count": int(len(controls)),
            }
        )
    orientations = pd.DataFrame.from_records(orientation_rows)
    if orientations.empty:
        return pd.DataFrame(), np.nan
    edges = orientations.groupby("edge_id", as_index=False).agg(
        edge_contrast=("orientation_contrast", "mean"),
        orientation_count=("orientation_contrast", "size"),
        control_count=("control_count", "sum"),
    )
    return edges, float(edges["edge_contrast"].mean())


def fixed_trajectory_columns() -> tuple[str, ...]:
    """Return the four annual-change column names."""

    return tuple(
        f"trajectory_change_{index}"
        for index in range(1, FIXED_TRAJECTORY_CHANGE_COUNT + 1)
    )


def build_fixed_four_change_trajectories(
    levels: pd.DataFrame,
    *,
    origin_year: int,
    minimum_valid_share: float = 0.80,
    log1p: bool = True,
    remove_city_year_mean: bool = True,
) -> pd.DataFrame:
    """Four annual changes of each cell from the origin year."""

    origin = int(origin_year)
    years = tuple(range(origin, origin + FIXED_TRAJECTORY_LEVEL_COUNT))
    work = levels.loc[pd.to_numeric(levels["year"], errors="coerce").isin(years)].copy()

    change_columns = fixed_trajectory_columns()
    records: list[pd.DataFrame] = []
    for city_id, city in work.groupby("city_id", sort=True):
        values = city.pivot(index="cell_id", columns="year", values="outcome_level")
        validity = city.pivot(index="cell_id", columns="year", values="valid_share")
        values = values.reindex(columns=years).apply(pd.to_numeric, errors="coerce")
        validity = validity.reindex(columns=years).apply(pd.to_numeric, errors="coerce")
        eligible = values.notna().all(axis=1) & validity.ge(
            float(minimum_valid_share)
        ).all(axis=1)
        values = values.loc[eligible]
        if values.empty:
            continue
        matrix = values.to_numpy(dtype=float)
        changes = annual_increments(
            matrix,
            log1p=bool(log1p),
            remove_city_year_mean=bool(remove_city_year_mean),
        )
        part = pd.DataFrame(changes, columns=change_columns)
        part.insert(0, "cell_id", values.index.astype(str).to_numpy())
        part.insert(0, "city_id", str(city_id))
        part["origin_year"] = origin
        part["endpoint_year"] = origin + FIXED_TRAJECTORY_CHANGE_COUNT
        part["initial_level"] = matrix[:, 0]
        part["endpoint_level"] = matrix[:, -1]
        part["trajectory_valid_change_count"] = np.isfinite(changes).sum(axis=1)
        records.append(part)
    columns = [
        "city_id",
        "cell_id",
        "origin_year",
        "endpoint_year",
        "initial_level",
        "endpoint_level",
        *change_columns,
        "trajectory_valid_change_count",
    ]
    return (
        pd.concat(records, ignore_index=True).loc[:, columns]
        if records
        else pd.DataFrame(columns=columns)
    )


def _exact_areas(exact_areas: pd.DataFrame) -> pd.DataFrame:
    result = exact_areas.loc[:, ["city_id", "cell_id", "clipped_area_m2"]].copy()
    result["city_id"] = result["city_id"].astype(str)
    result["cell_id"] = result["cell_id"].astype(str)
    result["clipped_area_m2"] = pd.to_numeric(
        result["clipped_area_m2"], errors="coerce"
    )
    if result["clipped_area_m2"].isna().any() or result["clipped_area_m2"].le(0).any():
        raise ValueError("exact-area panel contains non-positive or missing areas")
    return result


def build_preorigin_glcfcs_covariates(
    glcfcs: pd.DataFrame,
    exact_areas: pd.DataFrame,
    *,
    origin_year: int,
    minimum_valid_share: float = 0.80,
) -> pd.DataFrame:
    """GLC-FCS covariates of each cell over the four years before the origin."""

    origin = int(origin_year)
    years = tuple(range(origin - 4, origin))
    value_columns = [f"glcfcs_impervious_area_m2_{year}" for year in years]
    valid_columns = [f"glcfcs_valid_area_m2_{year}" for year in years]
    work = glcfcs.loc[:, ["city_id", "cell_id", *value_columns, *valid_columns]].copy()
    work["city_id"] = work["city_id"].astype(str)
    work["cell_id"] = work["cell_id"].astype(str)
    work = work.merge(
        _exact_areas(exact_areas),
        on=["city_id", "cell_id"],
        how="inner",
        validate="one_to_one",
    )
    exact = work["clipped_area_m2"].to_numpy(dtype=float)
    values = (
        work.loc[:, value_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )
    valid_area = (
        work.loc[:, valid_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )
    finite = np.isfinite(values).all(axis=1) & np.isfinite(valid_area).all(axis=1)
    values = np.clip(values, 0.0, exact[:, None])
    valid_area = np.clip(valid_area, 0.0, exact[:, None])
    valid_share = np.divide(
        valid_area,
        exact[:, None],
        out=np.full_like(valid_area, np.nan, dtype=float),
        where=exact[:, None] > 0.0,
    )
    eligible = finite & np.all(valid_share >= float(minimum_valid_share), axis=1)
    logged = np.log1p(values)
    time = np.arange(4, dtype=float)
    centred = time - time.mean()
    denominator = float(np.square(centred).sum())
    slope = logged @ centred / denominator
    changes = np.diff(logged, axis=1)
    result = work.loc[eligible, ["city_id", "cell_id"]].copy()
    result[PHYSICAL_HISTORY_COLUMNS[0]] = logged[eligible, -1]
    result[PHYSICAL_HISTORY_COLUMNS[1]] = slope[eligible]
    result[PHYSICAL_HISTORY_COLUMNS[2]] = np.std(changes[eligible], axis=1, ddof=0)
    return result.reset_index(drop=True)


def preorigin_years(origin_year: int) -> tuple[int, ...]:
    """Return the five level years ending at ``origin_year - 1``."""

    origin = int(origin_year)
    years = tuple(range(origin - PREORIGIN_LEVEL_COUNT, origin))
    return years


def build_preorigin_trajectories(
    glcfcs: pd.DataFrame,
    exact_areas: pd.DataFrame,
    *,
    origin_year: int,
    minimum_valid_share: float = 0.80,
) -> pd.DataFrame:
    """City-centred annual changes of each cell before the origin year."""

    origin = int(origin_year)
    years = preorigin_years(origin)
    value_columns = [f"glcfcs_impervious_area_m2_{year}" for year in years]
    valid_columns = [f"glcfcs_valid_area_m2_{year}" for year in years]
    areas = exact_areas.loc[:, ["city_id", "cell_id", "clipped_area_m2"]].copy()
    areas["city_id"] = areas["city_id"].astype(str)
    areas["cell_id"] = areas["cell_id"].astype(str)

    work = glcfcs.loc[:, ["city_id", "cell_id", *value_columns, *valid_columns]].copy()
    work["city_id"] = work["city_id"].astype(str)
    work["cell_id"] = work["cell_id"].astype(str)
    work = work.merge(
        areas, on=["city_id", "cell_id"], how="inner", validate="one_to_one"
    )

    exact = pd.to_numeric(work["clipped_area_m2"], errors="coerce").to_numpy(float)
    values = (
        work.loc[:, value_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )
    valid = (
        work.loc[:, valid_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    )
    finite = (
        np.isfinite(values).all(axis=1) & np.isfinite(valid).all(axis=1) & (exact > 0.0)
    )
    values = np.clip(values, 0.0, exact[:, None])
    valid = np.clip(valid, 0.0, exact[:, None])
    share = np.divide(
        valid,
        exact[:, None],
        out=np.full_like(valid, np.nan, dtype=float),
        where=exact[:, None] > 0.0,
    )
    eligible = finite & np.all(share >= float(minimum_valid_share), axis=1)

    increments = np.diff(np.log1p(values), axis=1)
    frame = work.loc[eligible, ["city_id", "cell_id"]].copy()
    kept = increments[eligible]
    columns = [
        f"preorigin_change_{position}" for position in range(PREORIGIN_CHANGE_COUNT)
    ]
    for position, column in enumerate(columns):
        frame[column] = kept[:, position]
    # centred on the city mean of each year, as for the outcomes
    frame[columns] = frame.groupby("city_id")[columns].transform(
        lambda block: block - block.mean()
    )
    return frame.reset_index(drop=True)


def preorigin_change_columns() -> tuple[str, ...]:
    return tuple(
        f"preorigin_change_{position}" for position in range(PREORIGIN_CHANGE_COUNT)
    )


def coherence_lookup(city_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Map cell identifier to its pre-origin increment vector."""

    columns = list(preorigin_change_columns())
    return {
        str(row.cell_id): np.asarray(
            [getattr(row, column) for column in columns], dtype=float
        )
        for row in city_frame.itertuples(index=False)
    }


def pair_coherence(left: np.ndarray, right: np.ndarray) -> float:
    """Fisher-transformed correlation of two pre-origin increment vectors."""

    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or a.size < 3:
        return float("nan")
    usable = np.isfinite(a) & np.isfinite(b)
    if int(usable.sum()) < a.size:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-12:
        return float("nan")
    rho = float(np.clip(np.dot(a, b) / denominator, -_CLIP, _CLIP))
    return float(np.arctanh(rho))


def attach_pair_coherence(
    pairs: pd.DataFrame,
    lookup: Mapping[str, np.ndarray],
    *,
    column: str = "preorigin_similarity",
) -> pd.DataFrame:
    """Add pre-origin pair coherence to an existing matched-pair table."""

    result = pairs.copy()
    values = np.full(len(result), np.nan, dtype=float)
    anchors = result["anchor"].astype(str).to_numpy()
    targets = result["target"].astype(str).to_numpy()
    cache: dict[tuple[str, str], float] = {}
    for position, (anchor, target) in enumerate(zip(anchors, targets, strict=True)):
        key = (anchor, target) if anchor <= target else (target, anchor)
        if key not in cache:
            left, right = lookup.get(anchor), lookup.get(target)
            cache[key] = (
                float("nan")
                if left is None or right is None
                else pair_coherence(left, right)
            )
        values[position] = cache[key]
    result[column] = values
    return result


def usable_match_sets(
    pairs: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Keep matched sets that retain one edge row and at least one control row."""

    work = pairs.dropna(subset=list(columns)).copy()
    if work.empty:
        return work
    counts = work.groupby("match_set_id")["is_edge"].agg(["sum", "size"])
    keep = counts.loc[counts["sum"].eq(1) & counts["size"].gt(1)].index
    return work.loc[work["match_set_id"].isin(keep)].copy()


def within_set_slope(
    pairs: pd.DataFrame,
    *,
    outcome: str = "future_similarity",
    covariate: str = "preorigin_similarity",
) -> tuple[float, int]:
    """Slope of the outcome on the covariate within matched sets."""

    work = usable_match_sets(pairs, [outcome, covariate])
    if work.empty:
        return float("nan"), 0
    grouped = work.groupby("match_set_id", sort=False)
    response = (work[outcome] - grouped[outcome].transform("mean")).to_numpy(float)
    prior = (work[covariate] - grouped[covariate].transform("mean")).to_numpy(float)
    finite = np.isfinite(response) & np.isfinite(prior)
    response, prior = response[finite], prior[finite]
    denominator = float(np.dot(prior, prior))
    if denominator <= 1e-12:
        return float("nan"), int(len(response))
    return float(np.dot(prior, response) / denominator), int(len(response))


def apply_preorigin_adjustment(
    pairs: pd.DataFrame,
    slope: float,
    *,
    outcome: str = "future_similarity",
    covariate: str = "preorigin_similarity",
    adjusted_column: str = "future_similarity_adjusted",
) -> pd.DataFrame:
    """Adjust the outcome for prior coherence.

    Each row is shifted by the slope times its deviation from the
    matched-set mean of prior coherence.
    """

    work = usable_match_sets(pairs, [outcome, covariate])
    if work.empty:
        result = pairs.copy()
        result[adjusted_column] = np.nan
        return result
    grouped = work.groupby("match_set_id", sort=False)
    deviation = work[covariate] - grouped[covariate].transform("mean")
    work[adjusted_column] = work[outcome] - float(slope) * deviation
    return work


def _cell_ntl_covariates(panel) -> pd.DataFrame:
    raw = np.asarray(panel.radiance, dtype=float)
    values = np.log1p(raw)
    time = np.arange(values.shape[1], dtype=float)
    centred = time - time.mean()
    denominator = float(np.square(centred).sum())
    slope = values @ centred / denominator if denominator > 0 else np.zeros(len(values))
    delta = np.diff(values, axis=1)
    phases = [
        values[:, panel.months.month == month].mean(axis=1)
        for month in range(1, 13)
        if np.any(panel.months.month == month)
    ]
    seasonal = (
        np.ptp(np.column_stack(phases), axis=1) if phases else np.zeros(len(values))
    )
    return pd.DataFrame(
        {
            "cell_id": np.asarray(panel.cell_ids, dtype=str),
            "mean_ntl": raw.mean(axis=1),
            "ntl_trend_monthly": slope,
            "ntl_delta_sd": np.std(delta, axis=1, ddof=0),
            "ntl_seasonal_amplitude": seasonal,
            "observed_coverage": panel.observed_coverage,
        }
    )


# Spatial distance decay and regional comparisons ----------------------------
def distance_features(r, model):
    if model == "power":
        return [np.log(r)]
    if model == "exponential":
        return [r - 1]
    raise ValueError(model)


def distance_objective(theta, basis, y):
    eta = np.full(y.size, theta[0])
    for coefficient, x in zip(theta[1:], basis):
        eta -= coefficient * x
    p = np.exp(eta)
    log_nonedge = np.log(-np.expm1(eta))
    residual = y - (1 - y) * p / (-np.expm1(eta))
    scale = max(float(y.sum()), 1.0)
    loss = -np.sum(y * eta + (1 - y) * log_nonedge) / scale
    grad = np.array([-residual.sum()] + [np.dot(residual, x) for x in basis]) / scale
    return loss, grad


def distance_probabilities(theta, basis):
    eta = np.full(len(basis[0]), theta[0])
    for coefficient, x in zip(theta[1:], basis):
        eta -= coefficient * x
    return np.exp(eta)


def fit_distance_model(r, y, model):
    basis = distance_features(r, model)
    slopes = np.array(
        [1.5] if model == "power" else [0.5] if model == "exponential" else [1.0, 0.1]
    )
    kernel = np.exp(-sum(b * x for b, x in zip(slopes, basis)))
    intercept = min(-0.01, np.log(max(y.sum(), 0.5) / kernel.sum()))
    result = minimize(
        distance_objective,
        np.r_[intercept, slopes],
        args=(basis, y),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-30.0, -1e-8)] + [(0.0, 20.0)] * len(basis),
        options={"maxiter": 200, "maxls": 50, "ftol": 1e-11, "gtol": 1e-7},
    )
    if not result.success:
        result = minimize(
            distance_objective,
            result.x,
            args=(basis, y),
            jac=True,
            method="SLSQP",
            bounds=[(-30.0, -1e-8)] + [(0.0, 20.0)] * len(basis),
            options={"maxiter": 400, "ftol": 1e-10},
        )
    if not result.success:
        raise RuntimeError(f"{model}: {result.message}")
    return result.x, -result.fun * max(y.sum(), 1.0)


def distance_loglikelihood(theta, r, y, model):
    basis = distance_features(r, model)
    eta = np.full(len(r), theta[0], dtype=float)
    for coefficient, feature in zip(theta[1:], basis):
        eta -= coefficient * feature
    # log probabilities, which stay finite where p underflows to zero
    terms = np.where(np.asarray(y, dtype=bool), eta, np.log(-np.expm1(eta)))
    if not np.isfinite(terms).all():
        raise ValueError("nonfinite held-out log likelihood")
    return float(terms.sum()), np.exp(eta)


def fit_regional_model(d, continuous=(), resolution=False, region=False):
    x = d[list(continuous)].copy()
    if resolution:
        x = pd.concat(
            [
                x,
                pd.get_dummies(
                    d.h3_resolution.astype(str),
                    prefix="resolution",
                    drop_first=True,
                    dtype=float,
                ),
            ],
            axis=1,
        )
    if region:
        dummy = pd.get_dummies(d.world_region, prefix="region", dtype=float)
        dummy = dummy.drop(columns="region_Sub-Saharan Africa")
        x = pd.concat([x, dummy], axis=1)
    x = sm.add_constant(x, has_constant="add")
    assert np.linalg.matrix_rank(x.to_numpy()) == x.shape[1]
    f = sm.OLS(d.alpha, x).fit(
        cov_type="cluster", cov_kwds={"groups": d.country_iso3}, use_t=True
    )
    rows = []
    for term in f.params.index:
        ci = f.conf_int().loc[term]
        rows.append(
            dict(
                term=term,
                estimate=f.params[term],
                ci_low=ci.iloc[0],
                ci_high=ci.iloc[1],
                p=f.pvalues[term],
                cities=len(d),
                countries=d.country_iso3.nunique(),
                condition_number=np.linalg.cond(x.to_numpy()),
            )
        )
    return rows


# Groups and extent of a reconstructed network --------------------------------
def labels_from_edges(n: int, edges: np.ndarray) -> np.ndarray:
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=n)
    labels[sizes[labels] < 2] = -1
    return labels.astype(np.int16)


def graph_summary(labels: np.ndarray) -> tuple[float, float, int]:
    linked = labels[labels >= 0]
    sizes = np.bincount(linked, minlength=len(labels))
    return (
        len(linked) / len(labels),
        float(sizes.max(initial=0) / len(labels)),
        int(np.count_nonzero(sizes)),
    )


# Alternative selection rules --------------------------------------------------
def plugin_binary_mi(symbols: np.ndarray) -> np.ndarray:
    """Plug-in mutual information in nats, times T', for every unordered pair."""
    x = symbols.astype(float)
    n, t = x.shape
    n11 = x @ x.T
    ones = x.sum(axis=1)
    n10 = ones[:, None] - n11
    n01 = ones[None, :] - n11
    n00 = t - n11 - n10 - n01
    total = 0.0
    for table, ra, cb in (
        (n11, ones[:, None], ones[None, :]),
        (n10, ones[:, None], t - ones[None, :]),
        (n01, t - ones[:, None], ones[None, :]),
        (n00, t - ones[:, None], t - ones[None, :]),
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            term = table * (
                np.log(np.maximum(table, 1e-12) * t)
                - np.log(np.maximum(ra * cb, 1e-12))
            )
        total = total + np.where(table > 0, term, 0.0)
    return total


def residual_correlations(x):
    centered = x - x.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered**2, axis=1))
    z = np.divide(
        centered,
        norm[:, None],
        out=np.zeros_like(centered),
        where=norm[:, None] > 1e-12,
    )
    l, r = np.triu_indices(len(x), 1)
    c = np.clip((z @ z.T)[l, r], -1.0, 1.0)
    c[(norm[l] <= 1e-12) | (norm[r] <= 1e-12)] = np.nan
    return c, l, r


# Integrated analyses ---------------------------------------------------------


def load_network_tables(directory=None):
    directory = Path(directory or DATA / "global_networks")
    return tuple(
        pd.read_parquet(directory / f"{name}.parquet")
        for name in ["networks", "nodes", "edges"]
    )


def candidate_pairs(nodes, edges):
    nodes = nodes.sort_values("cell_id").reset_index(drop=True)
    n = len(nodes)
    left, right = np.triu_indices(n, 1)
    xy = nodes[["x_km", "y_km"]].to_numpy(float)
    d = pdist(xy)
    mapping = {str(c): i for i, c in enumerate(nodes.cell_id)}
    keys = {
        min(mapping[str(a)], mapping[str(b)]) * n
        + max(mapping[str(a)], mapping[str(b)])
        for a, b in zip(edges.source, edges.target)
    }
    linked = np.isin(left * n + right, list(keys))
    assert linked.sum() == len(edges)
    return nodes, left, right, d, linked


def distance_profiles(nodes, edges):
    """Relative connection probability by separation bin."""
    nodes, left, right, d, y = candidate_pairs(nodes, edges)
    rows = []
    for unit, values, bins in [
        ("scaled", d / np.median(d), [0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, np.inf]),
        ("km", d, [0, 2.5, 5, 10, 15, 20, 30, 40, 60, np.inf]),
    ]:
        candidates = np.histogram(values, bins)[0]
        selected = np.histogram(values[y], bins)[0]
        enrichment = np.divide(
            selected / max(len(edges), 1),
            candidates / len(d),
            out=np.full(9, np.nan),
            where=candidates > 0,
        )
        if not len(edges):
            enrichment[:] = np.nan
        for b in range(9):
            rows.append(
                dict(
                    unit=unit,
                    bin_index=b,
                    candidate_pairs=int(candidates[b]),
                    selected_links=int(selected[b]),
                    enrichment=enrichment[b],
                )
            )
    return pd.DataFrame(rows)


def fit_network_distance(
    nodes,
    edges,
    *,
    cutoffs=(1.5,),
    fold_seed=20260923,
    city_id="",
    cross_validate=True,
):
    """Fit power law and exponential decay, scored on withheld cells."""
    nodes, left, right, d, linked = candidate_pairs(nodes, edges)
    y = linked.astype(float)
    n = len(nodes)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, left, d)
    np.minimum.at(nearest, right, d)
    spacing = float(np.median(nearest))
    city_seed = SEEDS["distance_folds"].get(str(city_id))
    if city_seed is None:
        city_seed = stable_seed(0, city_id)
    seed = city_seed + fold_seed
    rng = np.random.default_rng(seed)
    folds = np.empty(n, int)
    folds[rng.permutation(n)] = np.arange(n) % 5
    fits = []
    heldout = []
    for cutoff in cutoffs:
        keep = d > cutoff * spacing
        dd = d[keep]
        r = dd / (cutoff * spacing)
        yy = y[keep]
        if yy.sum() < 10:
            continue
        for model in ["power", "exponential"]:
            theta, ll = fit_distance_model(r, yy, model)
            predicted = distance_probabilities(theta, distance_features(r, model))
            order = np.argsort(dd, kind="stable")
            cdf_gap = np.max(
                np.abs(
                    np.cumsum(yy[order]) / yy.sum()
                    - np.cumsum(predicted[order]) / predicted.sum()
                )
            )
            fits.append(
                dict(
                    model=model,
                    cutoff=cutoff,
                    intercept=theta[0],
                    slope1=theta[1],
                    log_likelihood=ll,
                    nonlocal_edges=int(yy.sum()),
                    candidate_pairs=len(yy),
                    spacing_km=spacing,
                    status="ok",
                    n_nodes=n,
                    n_edges=len(edges),
                    median_pair_km=float(np.median(d)),
                    median_ntl=float(nodes.mean_ntl.median()),
                    log10_distance_range=float(np.log10(dd.max() / dd.min())),
                    distance_cdf_gap=float(cdf_gap),
                    aic=2 * len(theta) - 2 * ll,
                    fitted_edge_count=float(predicted.sum()),
                    max_probability=float(predicted.max()),
                    at_parameter_boundary=bool(np.any(theta[1:] > 19.99)),
                )
            )
        if not cross_validate or cutoff != 1.5 or yy.sum() < 20:
            continue
        masks = [
            (
                (folds[left[keep]] != f) & (folds[right[keep]] != f),
                (folds[left[keep]] == f) & (folds[right[keep]] == f),
            )
            for f in range(5)
        ]
        if min(int(yy[a].sum()) for a, b in masks) < 5 or not all(
            b.any() for a, b in masks
        ):
            continue
        for fold, (train, test) in enumerate(masks):
            for model in ["power", "exponential"]:
                theta, _ = fit_distance_model(r[train], yy[train], model)
                ll, _ = distance_loglikelihood(theta, r[test], yy[test], model)
                heldout.append(
                    dict(
                        model=model,
                        fold=fold,
                        test_pairs=int(test.sum()),
                        test_edges=int(yy[test].sum()),
                        log_likelihood=ll,
                    )
                )
    return pd.DataFrame(fits), pd.DataFrame(heldout)


def seasonal_exclusion(
    residual, *, random=False, seed=20260915, city_id="", window_index=10
):
    """Remove the three most variable calendar months, or three random ones.

    The random draw includes January when the most variable months do.
    """
    months = (np.arange(residual.shape[1]) + 1) % 12 + 1
    dispersion = np.array([np.std(residual[:, months == m]) for m in range(1, 13)])
    order = np.lexsort((np.arange(1, 13), -dispersion)) + 1
    removed = order[:3]
    if random:
        rng = np.random.default_rng(
            stable_seed(seed, "calendar_phase", city_id, window_index)
        )
        removed = (
            np.r_[1, rng.choice(np.arange(2, 13), 2, replace=False)]
            if 1 in order[:3]
            else rng.choice(np.arange(2, 13), 3, replace=False)
        )
    keep = ~np.isin(months, removed)
    symbols, threshold = activation(residual[:, keep])
    return mdl_reconstruct(symbols), dict(
        excluded_phases=sorted(removed.tolist()),
        threshold=threshold,
        remaining_changes=int(keep.sum()),
    )


def pearson_selection_comparison(residual, mdl_edges, *, fixed_cutoff=None):
    scores, left, right = residual_correlations(residual)
    finite = np.flatnonzero(np.isfinite(scores))
    order = finite[np.argsort(-scores[finite], kind="stable")]
    count = len(mdl_edges)
    if count > len(order):
        raise ValueError("Fewer defined Pearson pairs than selected MDL links")
    selected = np.column_stack([left, right])[order[:count]]
    cutoff = float(scores[order[count - 1]]) if count else np.nan
    original = {tuple(e) for e in np.asarray(mdl_edges, int)}
    overlap = len(original & {tuple(e) for e in selected}) / count if count else np.nan
    threshold_count = int(np.sum(scores >= cutoff)) if count else np.nan
    intersection = int(round(overlap * count)) if count else 0
    return dict(
        n_nodes=len(residual),
        candidate_pairs=len(scores),
        mdl_edges=count,
        finite_correlation_pairs=len(finite),
        undefined_correlation_pairs=len(scores) - len(finite),
        rho_star=cutoff,
        threshold_edges_at_star=threshold_count,
        cutoff_ties=int(np.sum(scores == cutoff)) if count else np.nan,
        exact_count_threshold_possible=threshold_count == count if count else None,
        rank_edge_overlap=overlap,
        rank_jaccard=intersection / (2 * count - intersection) if count else np.nan,
        count_matched_overlap=overlap,
        fixed_cutoff_edges=(
            int(np.sum(scores >= fixed_cutoff)) if fixed_cutoff is not None else None
        ),
    )


def selection_ablation(symbols):
    rmi = binary_rmi_matrix(symbols)
    mi = plugin_binary_mi(symbols)
    result = {}
    for name, indices in [
        ("rmi", select_mdl(rmi).edges),
        ("plugin_mi", select_mdl(mi).edges),
    ]:
        labels = labels_from_edges(len(symbols), indices)
        phi, reach, groups = graph_summary(labels)
        result[name] = dict(
            n_edges=len(indices),
            participation=phi,
            reach=reach,
            groups=groups,
        )
    return result


def reproduce_external_summaries():
    """Country contrasts and bootstrap intervals from the city-level results."""
    output = {}
    functional = functional_country_effects()
    for relation, g in functional.groupby("relation_type"):
        output["osm_" + relation] = country_block_bootstrap(
            g,
            effect_column="difference",
            draws=2000,
            seed=stable_seed(20260829, "functional", "w10_2022_2025", relation),
        )
    for source, origins in [
        ("io_lulc_built_capped", [2017, 2018, 2019]),
        ("open_buildings_adjusted_count", [2016, 2017, 2018, 2019]),
        ("glcfcs_impervious", [2016, 2017, 2018]),
    ]:
        frame = prepared(source + "_city_origin_effects.parquet")
        if "status" in frame:
            frame = frame.loc[frame.status.eq("ok")]
        seed = (
            stable_seed(20260831, source, "complete")
            if source != "glcfcs_impervious"
            else stable_seed(20260829, source, "fixed")
        )
        output[source] = aggregate_repeated_origin_effects(
            frame,
            effect_column="city_effect",
            expected_origins=origins,
            draws=2000,
            seed=seed,
        ).pooled
    prior = prepared("preorigin_coherence_city_effects.csv")
    for source, g in prior.groupby("source"):
        origins = sorted(g.origin_year.unique())
        for arm in ["preorigin", "adjusted"]:
            output[source + "__" + arm] = aggregate_repeated_origin_effects(
                g.dropna(subset=[arm]),
                effect_column=arm,
                expected_origins=origins,
                draws=2000,
                seed=20260921,
            ).pooled
    return output


def distance_decay_summary(city, heldout):
    """Country-bootstrap intervals of the decay exponent and the withheld-cell comparison.

    ``city`` holds the fitted exponent and the country of each city, and
    ``heldout`` the scores of both models on the withheld cells.
    """
    score = heldout.groupby(["city_id", "window_index", "model"])[
        ["log_likelihood", "test_pairs"]
    ].sum()
    paired = (1000 * score.log_likelihood / score.test_pairs).unstack("model")
    delta = (paired.power - paired.exponential).groupby("city_id").median()
    countries = city.set_index("city_id").country_name.loc[delta.index]
    return dict(
        alpha=country_cluster_interval(
            city.slope1,
            city.country_name,
            draws=1999,
            rng=recorded_bootstrap_rng("distance", "alpha", 20260923),
        ),
        gain=country_cluster_interval(
            delta,
            countries,
            draws=1999,
            rng=recorded_bootstrap_rng("distance", "heldout_gain", 20260923),
        ),
        fraction_power_better=country_cluster_interval(
            (delta > 1e-4).astype(float),
            countries,
            stat=np.mean,
            draws=1999,
            rng=recorded_bootstrap_rng("distance", "heldout_fraction", 20260923),
        ),
    )


def reproduce_tables(output=None, *, save=True, results=None, contrasts=None):
    """Write the analysis tables from the saved results (Table S1 is the coherence table)."""
    output = Path(output or RESULTS)
    results = Path(results or RESULTS)
    contrasts = contrasts or reproduce_external_summaries()
    if save:
        output.mkdir(exist_ok=True, parents=True)
    tables = {}
    degree = read_values(results / "common_form/degree.csv")
    tables["degree_distances"] = pd.DataFrame(
        [
            dict(grouping=label, classes=len(degree["n_" + key]),
                 largest_distance=degree["ks_" + key + "_max"])
            for key, label in [
                ("region", "World region"),
                ("size", "Cell count"),
                ("period", "Period"),
            ]
        ]
    )
    decay = distance_decay_summary(
        prepared("city_covariate_panel.csv"), prepared("distance_heldout_scores.parquet")
    )
    rows = [
        ("Power law exponent", decay["alpha"], 1),
        ("Cities where power law predicts better (%)", decay["fraction_power_better"], 100),
        ("Gain over exponential on withheld pairs", decay["gain"], 1),
    ]
    tables["distance_decay"] = pd.DataFrame(
        [
            dict(
                quantity=label,
                estimate=r["estimate"] * mult,
                ci_low=r["ci95"][0] * mult,
                ci_high=r["ci95"][1] * mult,
                cities=r["cities"],
                countries=r["countries"],
            )
            for label, r, mult in rows
        ]
    )
    coherence = []
    for source in [
        "io_lulc_built_capped",
        "open_buildings_adjusted_count",
        "glcfcs_impervious",
    ]:
        for arm in ["unadjusted", "adjusted", "preorigin"]:
            r = contrasts[source if arm == "unadjusted" else f"{source}__{arm}"]
            coherence.append(
                dict(
                    source=source,
                    arm=arm,
                    estimate=r["estimate"],
                    ci_low=r["ci_low"],
                    ci_high=r["ci_high"],
                    countries=r["country_count"],
                )
            )
    tables["coherence"] = pd.DataFrame(coherence)
    if save:
        for name, frame in tables.items():
            frame.to_csv(output / f"table_{name}.csv", index=False)
    return tables


def analysis_inputs(directory=None):
    """Load the amenity counts and the annual built area, building and impervious data."""
    directory = Path(directory or DATA / "inputs")
    composition = pd.read_parquet(directory / "osm_composition.parquet")
    history = pd.read_parquet(directory / "glcfcs_history.parquet")
    if (directory / "physical_levels.parquet").is_file():
        levels = pd.read_parquet(directory / "physical_levels.parquet")
    else:
        io = pd.read_parquet(directory / "io_lulc_levels.parquet").assign(
            source="io_lulc_built_capped"
        )
        glc = extract_outcome_levels(
            history,
            years=range(2016, 2023),
            value_spec="glcfcs_impervious_area_m2_{year}",
            valid_spec="glcfcs_valid_share_{year}",
        ).assign(source="glcfcs_impervious")
        ob_path = directory / "open_buildings_levels.parquet"
        ob = pd.read_parquet(ob_path).assign(source="open_buildings_adjusted_count")
        levels = pd.concat([io, glc, ob], ignore_index=True)
    monthly = directory / "monthly_radiance.parquet"
    if not monthly.is_file():
        monthly = DATA / "observations/monthly_radiance.parquet"
    return composition, levels, history, monthly


def physical_city_matches(nodes, edges, trajectory, history, panel, *, source, origin):
    """Apply the eligibility rules and endpoint matching to one city-origin."""
    if len(trajectory) < 20 or len(nodes) < 20 or len(edges) < 10:
        return nodes, pd.DataFrame()
    cov = _cell_ntl_covariates(panel)
    work = nodes.drop(
        columns=[c for c in cov if c != "cell_id"], errors="ignore"
    ).merge(cov, on="cell_id", validate="one_to_one")
    work["centre_distance_km"] = np.hypot(work.x_km, work.y_km)
    work = work.merge(
        trajectory[["cell_id", "initial_level"]],
        on="cell_id",
        how="left" if source == "glcfcs_impervious" else "inner",
        validate="one_to_one",
    ).rename(columns={"initial_level": "initial_outcome"})
    columns = list(BASE_MATCH_COLUMNS)
    if source != "glcfcs_impervious":
        work = work.merge(
            history.drop(columns="city_id"),
            on="cell_id",
            how="inner",
            validate="one_to_one",
        )
        columns += list(PHYSICAL_HISTORY_COLUMNS)
    columns = [c for c in columns if c in work]
    if source == "glcfcs_impervious":
        # GLC-FCS rows without a valid outcome are dropped after matching
        selected = edges
    else:
        eligible = set(work.cell_id)
        selected = edges[edges.source.isin(eligible) & edges.target.isin(eligible)]
        if len(work) < 20 or len(selected) < 10:
            return work, pd.DataFrame()
    lookup = {
        r.cell_id: np.array([getattr(r, c) for c in fixed_trajectory_columns()])
        for r in trajectory.itertuples()
    }
    pairs = endpoint_anchored_pair_table(
        work,
        selected,
        lookup,
        match_columns=columns,
        statistic="pearson_fisher_z",
        settings=EndpointMatchSettings(
            seed=stable_seed(
                20260829 if source == "glcfcs_impervious" else 20260831,
                source,
                origin,
                panel.city_id,
            )
        ),
    )
    return work, pairs


DISTANCE_DISPLAY_BOUNDS = np.r_[0.0, 2.0 ** np.arange(-5.0, 5.01, 0.5), np.inf]


def distance_model_bins(nodes, edges, fits):
    """Observed and fitted connection probabilities by separation bin."""
    primary = (
        fits[fits.cutoff.eq(1.5) & fits.nonlocal_edges.ge(20)] if len(fits) else fits
    )
    if primary.empty:
        return pd.DataFrame()
    _, _, _, d, y = candidate_pairs(nodes, edges)
    keep = d > 1.5 * primary.spacing_km.iloc[0]
    r = d[keep] / (1.5 * primary.spacing_km.iloc[0])
    scaled = d[keep] / float(primary.median_pair_km.iloc[0])
    counts = np.histogram(scaled, DISTANCE_DISPLAY_BOUNDS)[0]
    hits = np.histogram(scaled[y[keep]], DISTANCE_DISPLAY_BOUNDS)[0]
    baseline = float(y.mean())
    result = pd.DataFrame(
        dict(bin_index=np.arange(len(counts)), candidate_pairs=counts, links=hits)
    )
    denominator = counts * baseline
    result["observed"] = np.divide(
        hits, denominator, out=np.full(len(counts), np.nan), where=counts > 0
    )
    for fit in primary.itertuples(index=False):
        prediction = distance_probabilities(
            np.array([fit.intercept, fit.slope1]), distance_features(r, fit.model)
        )
        expected = np.histogram(scaled, DISTANCE_DISPLAY_BOUNDS, weights=prediction)[0]
        result[fit.model] = np.divide(
            expected, denominator, out=np.full(len(counts), np.nan), where=counts > 0
        )
    return result


def distance_summary_inputs(fits, heldout, bins, metadata, nodes, output):
    """Reduce fitted windows to cities and produce the inputs for the distance-decay figures."""
    if fits.empty:
        return
    primary = fits[
        fits.model.eq("power") & fits.cutoff.eq(1.5) & fits.nonlocal_edges.ge(20)
    ]
    if primary.empty:
        return
    fields = [
        "slope1",
        "median_pair_km",
        "spacing_km",
        "n_nodes",
        "median_ntl",
        "log10_distance_range",
        "distance_cdf_gap",
    ]
    city = primary.groupby("city_id", as_index=False)[fields].median()
    covariates = []
    ng = {k: v for k, v in nodes.groupby("network_id", sort=False)}
    eligible = set(zip(primary.city_id, primary.window_index))
    for rec in metadata.itertuples(index=False):
        if (rec.city_id, rec.window_index) not in eligible:
            continue
        n = ng[rec.network_id]
        covariates.append(
            dict(
                city_id=rec.city_id,
                h3_resolution=int(n.h3_resolution.iloc[0]),
                median_radiance=float(n.mean_ntl.median()),
            )
        )
    cov = pd.DataFrame(covariates).groupby("city_id", as_index=False).median()
    geography = metadata.drop_duplicates("city_id")[
        ["city_id", "country_iso3", "country_name", "world_region"]
    ]
    city = city.merge(cov, on="city_id", validate="one_to_one").merge(
        geography, on="city_id", validate="one_to_one"
    )
    city = city.assign(
        alpha=city.slope1,
        log_radiance=np.log1p(city.median_radiance),
        log_nodes=np.log(city.n_nodes),
        log_scale=np.log(city.median_pair_km),
    )
    city.to_csv(output / "city_covariate_panel.csv", index=False)
    _, regions = distance_penalties(city)
    regions.to_csv(output / "regional_distance_penalties.csv", index=False)
    if (
        city.country_iso3.nunique() >= 2
        and len(city) > 30
        and city.world_region.nunique() >= 7
    ):
        regional_regressions(city).to_csv(
            output / "regional_regressions.csv", index=False
        )
    if bins.empty:
        return
    bins.to_parquet(
        output / "distance_model_bins.parquet", compression="zstd", index=False
    )
    fields = ["observed", "power", "exponential"]
    city_bins = bins.groupby(["city_id", "bin_index"])[fields].median().reset_index()
    ids = sorted(city_bins.city_id.unique())
    countries = geography.set_index("city_id").loc[ids, "country_iso3"].to_numpy()
    groups = [np.flatnonzero(countries == c) for c in np.unique(countries)]
    values = {
        f: city_bins.pivot(index="city_id", columns="bin_index", values=f)
        .reindex(ids)
        .to_numpy()
        for f in fields
    }
    rng = np.random.default_rng(20260925)
    boots = {f: [] for f in fields}
    for _ in range(1999):
        take = np.concatenate(
            [groups[k] for k in rng.integers(len(groups), size=len(groups))]
        )
        for field in fields:
            block = values[field][take]
            count = np.isfinite(block).sum(axis=0)
            boots[field].append(
                np.divide(
                    np.nansum(block, axis=0),
                    count,
                    out=np.full(block.shape[1], np.nan),
                    where=count > 0,
                )
            )
    records = []
    for b, (left, right) in enumerate(
        zip(DISTANCE_DISPLAY_BOUNDS[:-1], DISTANCE_DISPLAY_BOUNDS[1:])
    ):
        count = int(np.isfinite(values["observed"][:, b]).sum())
        finite = left > 0 and np.isfinite(right)
        rec = dict(
            bin_index=b,
            left=left,
            right=right,
            cities=count,
            x=float(np.sqrt(left * right)) if finite else np.nan,
            display=bool(finite and count >= np.ceil(0.2 * len(ids))),
            zero_cities=int(np.sum(values["observed"][:, b] == 0)),
        )
        for field in fields:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rec[field] = float(np.nanmean(values[field][:, b]))
                rec[field + "_low"], rec[field + "_high"] = np.nanquantile(
                    np.array(boots[field])[:, b], [0.025, 0.975]
                )
        records.append(rec)
    pd.DataFrame(records).to_csv(output / "model_display_summary.csv", index=False)


def run_full_analyses(
    inputs=None, *, network_directory=None, monthly_path=None, output=None
):
    """Recompute spatial, functional and physical comparisons from cell-level inputs."""
    output = Path(output or RESULTS / "full_analyses")
    output.mkdir(parents=True, exist_ok=True)
    composition, levels, glc, input_monthly = analysis_inputs(inputs)
    monthly_path = Path(monthly_path or input_monthly)
    metadata, nodes, edges = load_network_tables(network_directory)
    valid = metadata[metadata.status.str.startswith("valid")]
    nodegroups = {k: v for k, v in nodes.groupby("network_id", sort=False)}
    edgegroups = {k: v for k, v in edges.groupby("network_id", sort=False)}
    empty = edges.iloc[:0]
    profiles = []
    fits = []
    cv = []
    model_bins = []
    distance_cities = []
    for rec in valid.itertuples(index=False):
        n = nodegroups[rec.network_id]
        e = edgegroups.get(rec.network_id, empty)
        p = distance_profiles(n, e)
        p["network_id"] = rec.network_id
        p["city_id"] = rec.city_id
        p["window_index"] = rec.window_index
        p["eligible"] = rec.n_nodes >= 40 and rec.n_edges >= 20
        p = p.rename(
            columns={
                "candidate_pairs": "candidate_count",
                "selected_links": "edge_count",
            }
        )
        p["density"] = len(e) / (len(n) * (len(n) - 1) / 2)
        p["connection_probability"] = p.edge_count / p.candidate_count.replace(
            0, np.nan
        )
        profiles.append(p)
        distance_cities.append(
            dict(city_id=rec.city_id, world_region=rec.world_region)
        )
        if rec.n_nodes >= 40 and rec.n_edges >= 20 and rec.window_index in [0, 4, 10]:
            f, h = fit_network_distance(n, e, city_id=rec.city_id)
            for frame in [f, h]:
                frame["city_id"] = rec.city_id
                frame["window_index"] = rec.window_index
            fits.append(f)
            cv.append(h)
            model_bins.append(
                distance_model_bins(n, e, f).assign(
                    city_id=rec.city_id, window_index=rec.window_index
                )
            )
    for name, frames in [
        ("distance_kernel_fits", fits),
        ("distance_heldout_scores", cv),
    ]:
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        result.to_parquet(output / f"{name}.parquet", compression="zstd", index=False)
    profile_frame = pd.concat(profiles, ignore_index=True)
    profile_frame.to_parquet(
        output / "distance_city_window_bins.parquet", compression="zstd", index=False
    )
    pd.DataFrame(distance_cities).drop_duplicates("city_id").to_parquet(
        output / "distance_groups.parquet", compression="zstd", index=False
    )
    distance_summary_inputs(
        pd.concat(fits, ignore_index=True) if fits else pd.DataFrame(),
        pd.concat(cv, ignore_index=True) if cv else pd.DataFrame(),
        pd.concat(model_bins, ignore_index=True) if model_bins else pd.DataFrame(),
        metadata,
        nodes,
        output,
    )
    radiance_states(metadata, nodes).to_csv(output / "radiance_states.csv", index=False)
    functional = []
    for window in [10]:
        ng = []
        eg = []
        for rec in valid[valid.window_index.eq(window)].itertuples(index=False):
            n = nodegroups[rec.network_id].copy()
            e = edgegroups.get(rec.network_id, empty).copy()
            n["city_id"] = rec.city_id
            e["city_id"] = rec.city_id
            ng.append(n)
            eg.append(e)
        if not ng:
            continue
        _, matches = validate_functional_edges(
            nodes=pd.concat(ng),
            edges=pd.concat(eg),
            composition=composition,
            brightness_bins=8,
            distance_bins=8,
            matched_nonedges_per_edge=5,
            seed=stable_seed(
                20260829, "functional", f"w{window:02d}_{2012+window}_{2015+window}"
            ),
        )
        matches["window_index"] = window
        functional.append(matches)
    functional_matches = (
        pd.concat(functional, ignore_index=True) if functional else pd.DataFrame()
    )
    functional_matches.to_parquet(
        output / "functional_matches.parquet", compression="zstd", index=False
    )
    country_lookup = valid.drop_duplicates("city_id").set_index("city_id").country_iso3
    functional_city = pd.DataFrame(
        columns=[
            "city_id",
            "window_index",
            "relation_type",
            "city_effect",
            "country_iso3",
        ]
    )
    if not functional_matches.empty:
        functional_city = (
            functional_matches.groupby(
                ["city_id", "window_index", "relation_type"], as_index=False
            )
            .difference.mean()
            .rename(columns={"difference": "city_effect"})
        )
        functional_city["country_iso3"] = functional_city.city_id.map(country_lookup)
    functional_city.to_parquet(
        output / "functional_city_effects.parquet", compression="zstd", index=False
    )
    return run_physical_analyses(
        metadata,
        nodes,
        edges,
        levels,
        glc,
        monthly_path,
        output,
        functional_city=functional_city,
    )


def run_physical_analyses(
    metadata,
    nodes,
    edges,
    levels,
    glc,
    monthly_path,
    output,
    *,
    functional_city=None,
):
    """Estimate the physical matches and the prior-coherence adjustment."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Include outcome cells that never enter a nighttime-light network.
    areas = pd.read_parquet(
        DATA / "spatial/cells.parquet",
        columns=["city_id", "cell_id", "clipped_area_m2"],
    )
    valid = metadata[metadata.status.str.startswith("valid")]
    nodegroups = {key: part for key, part in nodes.groupby("network_id", sort=False)}
    edgegroups = {key: part for key, part in edges.groupby("network_id", sort=False)}
    empty = edges.iloc[:0]
    if functional_city is None:
        functional_city = pd.DataFrame(
            columns=[
                "city_id",
                "window_index",
                "relation_type",
                "city_effect",
                "country_iso3",
            ]
        )
    physical = []
    balances = []
    prior_pairs = []
    for source, origins, history_matching in [
        ("io_lulc_built_capped", [2017, 2018, 2019], True),
        ("open_buildings_adjusted_count", [2016, 2017, 2018, 2019], True),
        ("glcfcs_impervious", [2016, 2017, 2018], False),
    ]:
        for origin in origins:
            trajectories = build_fixed_four_change_trajectories(
                levels[levels.source.eq(source)],
                origin_year=origin,
                minimum_valid_share=0.9 if source.startswith("open_buildings") else 0.8,
            )
            history = build_preorigin_glcfcs_covariates(
                glc, areas, origin_year=origin
            )
            past = build_preorigin_trajectories(glc, areas, origin_year=origin)
            window = origin - 2016
            validate_prospective_timing(WINDOWS[window][2], f"{origin}-01-01")
            for rec in valid[valid.window_index.eq(window)].itertuples(index=False):
                n = nodegroups[rec.network_id]
                e = edgegroups.get(rec.network_id, empty)
                trajectory = trajectories[trajectories.city_id.eq(rec.city_id)]
                if len(trajectory) < 20 or len(e) < 10:
                    continue
                rows = read_city_monthly(monthly_path, rec.city_id)
                panel = build_city_radiance_panel(
                    rows, start=rec.window_start, end=rec.window_end
                )
                n, pairs = physical_city_matches(
                    n,
                    e,
                    trajectory,
                    history[history.city_id.eq(rec.city_id)],
                    panel,
                    source=source,
                    origin=origin,
                )
                if pairs.empty:
                    continue
                if history_matching:
                    balance = summarize_endpoint_matching_balance(pairs, n)
                    balance = balance.assign(
                        source=source,
                        city_id=rec.city_id,
                        country_iso3=rec.country_iso3,
                        origin_year=origin,
                    )
                    balances.append(balance)
                _, effect = summarize_endpoint_contrasts(pairs)
                physical.append(
                    dict(
                        source=source,
                        city_id=rec.city_id,
                        country_iso3=rec.country_iso3,
                        origin_year=origin,
                        city_effect=effect,
                    )
                )
                pairs = attach_pair_coherence(
                    pairs, coherence_lookup(past[past.city_id.eq(rec.city_id)])
                )
                pairs["match_set_id"] = (
                    rec.city_id + "__" + str(origin) + "__" + pairs.match_set_id
                )
                for key, value in [
                    ("source", source),
                    ("city_id", rec.city_id),
                    ("country_iso3", rec.country_iso3),
                    ("origin_year", origin),
                ]:
                    pairs[key] = value
                prior_pairs.append(pairs)
    physical_city = pd.DataFrame(
        physical,
        columns=["source", "city_id", "country_iso3", "origin_year", "city_effect"],
    )
    physical_city.to_parquet(
        output / "physical_city_effects.parquet", compression="zstd", index=False
    )
    if balances:
        balance_frame = pd.concat(balances, ignore_index=True)
        balance_frame.to_csv(
            output / "matching_balance_by_city_origin.csv", index=False
        )
        pd.concat(
            [
                aggregate_matching_balance(part).assign(source=source)
                for source, part in balance_frame.groupby("source", sort=True)
            ],
            ignore_index=True,
        ).to_csv(output / "matching_balance.csv", index=False)
    pairs = (
        pd.concat(prior_pairs, ignore_index=True)
        if prior_pairs
        else pd.DataFrame(columns=["source"])
    )
    adjusted = []
    slopes = []
    for source, g in pairs.groupby("source", sort=True):
        slope, n = within_set_slope(g)
        slopes.append(dict(source=source, slope=slope, rows=n))
        if not np.isfinite(slope):
            continue
        g = apply_preorigin_adjustment(g, slope)
        for (city, origin, country), part in g.groupby(
            ["city_id", "origin_year", "country_iso3"], sort=True
        ):
            effects = {}
            for arm, column in [
                ("preorigin", "preorigin_similarity"),
                ("unadjusted", "future_similarity"),
                ("adjusted", "future_similarity_adjusted"),
            ]:
                copy = part.copy()
                copy["future_similarity"] = part[column]
                _, effects[arm] = summarize_endpoint_contrasts(copy)
            adjusted.append(
                dict(
                    source=source,
                    city_id=city,
                    origin_year=origin,
                    country_iso3=country,
                    **effects,
                )
            )
    pd.DataFrame(
        adjusted,
        columns=[
            "source",
            "city_id",
            "origin_year",
            "country_iso3",
            "preorigin",
            "unadjusted",
            "adjusted",
        ],
    ).to_parquet(
        output / "prior_adjusted_city_effects.parquet", compression="zstd", index=False
    )
    pd.DataFrame(slopes, columns=["source", "slope", "rows"]).to_csv(
        output / "prior_coherence_slopes.csv", index=False
    )
    return output


def season_adjusted_changes(radiance):
    """Apply log changes and per-cell calendar centring before common mode removal."""
    x = np.diff(np.log1p(radiance), axis=1)
    for phase in range(12):
        idx = np.arange(phase, x.shape[1], 12)
        x[:, idx] -= x[:, idx].mean(axis=1, keepdims=True)
    return x


def finalize_pearson_comparison(frame, metadata, monthly_path, output):
    """Apply the median count-matched cutoff to every valid network."""
    cutoff = float(frame.rho_star.median())
    records = []
    for cid, city in metadata.groupby("city_id", sort=True):
        rows = read_city_monthly(monthly_path, cid)
        for rec in city.itertuples(index=False):
            panel = build_city_radiance_panel(
                rows, start=rec.window_start, end=rec.window_end
            )
            scores, _, _ = residual_correlations(residual_changes(panel.radiance))
            count = int(np.sum(scores >= cutoff))
            records.append(
                dict(
                    city_id=cid,
                    window_index=rec.window_index,
                    fixed_cutoff_edges=count,
                    fixed_density=count / (rec.n_nodes * (rec.n_nodes - 1) / 2),
                    fixed_to_mdl_density_ratio=(
                        count / rec.n_edges if rec.n_edges else np.nan
                    ),
                )
            )
    result = frame.drop(columns="fixed_cutoff_edges").merge(
        pd.DataFrame(records), on=["city_id", "window_index"], validate="one_to_one"
    )
    result = result.rename(
        columns={
            "fixed_cutoff_edges": "fixed_threshold_edges",
            "fixed_to_mdl_density_ratio": "density_ratio",
        }
    ).merge(
        metadata[["city_id", "window_index", "country_iso3"]],
        on=["city_id", "window_index"],
        validate="one_to_one",
    )
    result.to_parquet(output / "pearson.parquet", compression="zstd", index=False)
    result.to_csv(output / "pearson_comparison.csv", index=False)
    return result


def aggregate_matching_balance(balance):
    """Match-set-weighted signed balance for each origin and history covariate."""
    rows = []
    for (origin, covariate), part in balance.groupby(
        ["origin_year", "covariate"], sort=True
    ):
        keep = np.isfinite(part.postmatch_smd) & part.match_set_count.gt(0)
        part = part[keep]
        if len(part):
            value = float(np.average(part.postmatch_smd, weights=part.match_set_count))
            rows.append(
                dict(
                    origin_year=int(origin),
                    covariate=covariate,
                    city_count=part.city_id.nunique(),
                    match_set_count=int(part.match_set_count.sum()),
                    postmatch_smd=value,
                    absolute_postmatch_smd=abs(value),
                )
            )
    return pd.DataFrame(rows)


def seasonal_external_validation(
    monthly_path, metadata, nodes, output, *, inputs=None
):
    """Functional and history-matched IO effects on each seasonal reconstruction."""
    composition, levels, glc, _ = analysis_inputs(inputs)
    valid = metadata[metadata.status.str.startswith("valid")]
    ng = {key: value for key, value in nodes.groupby("network_id", sort=False)}
    # Include outcome cells that never enter a nighttime-light network.
    areas = pd.read_parquet(
        DATA / "spatial/cells.parquet",
        columns=["city_id", "cell_id", "clipped_area_m2"],
    )
    physical = {}
    for origin in [2017, 2018, 2019]:
        trajectory = build_fixed_four_change_trajectories(
            levels[levels.source.eq("io_lulc_built_capped")],
            origin_year=origin,
            minimum_valid_share=0.8,
        )
        history = build_preorigin_glcfcs_covariates(glc, areas, origin_year=origin)
        physical[origin] = (trajectory, history)
    records, balances = [], []
    for cid, city in valid.groupby("city_id", sort=True):
        rows = read_city_monthly(monthly_path, cid)
        for rec in city[city.window_index.isin([1, 2, 3, 10])].itertuples(index=False):
            n = ng[rec.network_id]
            panel = build_city_radiance_panel(
                rows, start=rec.window_start, end=rec.window_end
            )
            for variant in ["top3", "random3"]:
                path = (
                    output
                    / "seasonal_graphs"
                    / cid
                    / f"w{rec.window_index:02d}_{variant}.parquet"
                )
                e = pd.read_parquet(path)
                if rec.window_index == 10:
                    work = n.assign(city_id=cid)
                    _, matches = validate_functional_edges(
                        nodes=work,
                        edges=e,
                        composition=composition,
                        brightness_bins=8,
                        distance_bins=8,
                        matched_nonedges_per_edge=5,
                        seed=stable_seed(20260915, "functional", cid),
                    )
                    if not matches.empty:
                        for relation, part in matches.groupby("relation_type"):
                            records.append(
                                dict(
                                    city_id=cid,
                                    country_iso3=rec.country_iso3,
                                    variant=variant,
                                    window_index=10,
                                    test="functional",
                                    relation_type=relation,
                                    city_effect=float(part.difference.mean()),
                                    matched_pairs=len(part),
                                )
                            )
                else:
                    origin = 2016 + rec.window_index
                    trajectory, history = physical[origin]
                    work, pairs = physical_city_matches(
                        n,
                        e,
                        trajectory[trajectory.city_id.eq(cid)],
                        history[history.city_id.eq(cid)],
                        panel,
                        source="io_lulc_built_capped",
                        origin=origin,
                    )
                    if pairs.empty:
                        continue
                    contrasts, effect = summarize_endpoint_contrasts(pairs)
                    if not np.isfinite(effect):
                        continue
                    records.append(
                        dict(
                            city_id=cid,
                            country_iso3=rec.country_iso3,
                            variant=variant,
                            window_index=rec.window_index,
                            origin_year=origin,
                            test="physical",
                            city_effect=effect,
                            matched_edges=len(contrasts),
                            matched_pairs=len(pairs),
                        )
                    )
                    balances.append(
                        summarize_endpoint_matching_balance(pairs, work).assign(
                            city_id=cid, origin_year=origin, variant=variant
                        )
                    )
    frame = pd.DataFrame(
        records,
        columns=[
            "city_id",
            "country_iso3",
            "variant",
            "window_index",
            "origin_year",
            "test",
            "relation_type",
            "city_effect",
            "matched_edges",
            "matched_pairs",
        ],
    )
    frame.to_parquet(
        output / "seasonal_validation_city_effects.parquet",
        compression="zstd",
        index=False,
    )
    balance = (
        pd.concat(balances, ignore_index=True)
        if balances
        else pd.DataFrame(columns=["variant"])
    )
    balance.to_csv(output / "seasonal_matching_balance.csv", index=False)
    return frame


def selection_benchmark_cohort(metadata, nodes, monthly_path):
    """Draw 160 cities and keep those with enough completely observed cells."""
    latest = metadata[
        metadata.status.str.startswith("valid") & metadata.window_index.eq(10)
    ]
    cities = np.array(sorted(latest.city_id.unique()))
    chosen = np.sort(
        np.random.default_rng(20260903).choice(
            cities, size=min(160, len(cities)), replace=False
        )
    )
    groups = {
        key: set(part.cell_id) for key, part in nodes.groupby("network_id", sort=False)
    }
    lookup = latest.set_index("city_id").network_id
    records = []
    for city in chosen:
        rows = read_city_monthly(monthly_path, city)
        rows = rows[rows.analysis_cell_id.isin(groups[lookup.loc[city]])]
        try:
            panel = build_city_radiance_panel(
                rows,
                start="2022-01-01",
                end="2025-12-31",
                min_cell_month_coverage=1.0,
                interpolate_limit_months=0,
                min_city_cells=1,
            )
            count = len(panel.cell_ids)
        except ValueError as error:
            if "complete cells remain" not in str(error):
                raise
            count = 0
        records.append(dict(city_id=city, complete_cells=count, eligible=count >= 40))
    return pd.DataFrame(records)


def reconstruct_sensitivity_city(task):
    """Rebuild the sensitivity networks of one city."""
    cid, city, eg, monthly_path, output, selection_city = task
    empty = next(iter(eg.values())).iloc[:0]
    seasonal = []
    ablation = []
    pearson = []
    rows = read_city_monthly(monthly_path, cid)
    for rec in city.itertuples(index=False):
        panel = build_city_radiance_panel(
            rows, start=rec.window_start, end=rec.window_end
        )
        ids = np.asarray(panel.cell_ids)
        e = eg.get(rec.network_id, empty)
        changes = season_adjusted_changes(panel.radiance)
        residual = changes - np.median(changes, axis=0, keepdims=True)
        symbols, _ = activation(residual)
        native = mdl_reconstruct(symbols)
        pearson.append(
            dict(
                city_id=cid,
                window_index=rec.window_index,
                **pearson_selection_comparison(residual, native.edges),
            )
        )
        if selection_city and rec.window_index == 10:
            # The selection comparison uses complete observations, without interpolation.
            selection_panel = build_city_radiance_panel(
                rows,
                start=rec.window_start,
                end=rec.window_end,
                min_cell_month_coverage=1.0,
                interpolate_limit_months=0,
                min_city_cells=40,
            )
            ablation.extend(
                dict(city_id=cid, window_index=10, variant=k, **v)
                for k, v in selection_ablation(
                    activation(residual_changes(selection_panel.radiance))[0]
                ).items()
            )
        if rec.window_index in [1, 2, 3, 10]:
            for name, random in [("top3", False), ("random3", True)]:
                rebuilt, details = seasonal_exclusion(
                    residual,
                    random=random,
                    city_id=cid,
                    window_index=rec.window_index,
                )
                phi, reach, groups = graph_summary(
                    labels_from_edges(len(ids), rebuilt.edges)
                )
                native_pairs = {
                    tuple(sorted(pair))
                    for pair in e[["source", "target"]].itertuples(
                        index=False, name=None
                    )
                }
                rebuilt_pairs = {tuple(sorted(pair)) for pair in ids[rebuilt.edges]}
                seasonal.append(
                    dict(
                        participation=phi,
                        reach=reach,
                        components=groups,
                        native_edge_overlap=len(native_pairs & rebuilt_pairs),
                        city_id=cid,
                        window_index=rec.window_index,
                        variant=name,
                        edges=len(rebuilt.edges),
                        native_edges=len(e),
                        **details,
                    )
                )
                ee = pd.DataFrame(
                    dict(
                        source=ids[rebuilt.edges[:, 0]],
                        target=ids[rebuilt.edges[:, 1]],
                        weight=rebuilt.edge_scores,
                    )
                )
                ee.insert(0, "city_id", cid)
                folder = output / "seasonal_graphs" / cid
                folder.mkdir(parents=True, exist_ok=True)
                ee.to_parquet(
                    folder / f"w{rec.window_index:02d}_{name}.parquet",
                    compression="zstd",
                    index=False,
                )
    print("Completed sensitivity reconstructions:", cid, flush=True)
    return seasonal, ablation, pearson


def run_network_sensitivities(
    monthly_path,
    *,
    network_directory=None,
    inputs=None,
    output=None,
    jobs=1,
):
    """Rebuild the networks of the seasonal test and the other selection rules."""
    output = Path(output or RESULTS / "network_sensitivities")
    output.mkdir(parents=True, exist_ok=True)
    metadata, nodes, edges = load_network_tables(network_directory)
    valid = metadata[metadata.status.str.startswith("valid")]
    eg = {k: v for k, v in edges.groupby("network_id", sort=False)}
    empty = edges.iloc[:0]
    seasonal = []
    ablation = []
    pearson = []
    selection_cohort = selection_benchmark_cohort(valid, nodes, monthly_path)
    selection_cohort.to_csv(output / "selection_cohort.csv", index=False)
    selection_cities = set(selection_cohort.loc[selection_cohort.eligible, "city_id"])

    def tasks():
        for cid, city in valid.groupby("city_id", sort=True):
            yield (
                cid,
                city,
                {key: eg.get(key, empty) for key in city.network_id},
                monthly_path,
                output,
                cid in selection_cities,
            )

    def collect(results):
        for result in results:
            seasonal.extend(result[0])
            ablation.extend(result[1])
            pearson.extend(result[2])

    if jobs == 1:
        collect(map(reconstruct_sensitivity_city, tasks()))
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            collect(pool.map(reconstruct_sensitivity_city, tasks()))
    for name, records in [
        ("seasonal_reconstruction", seasonal),
        ("selection_ablation", ablation),
        ("pearson", pearson),
    ]:
        pd.DataFrame(records).to_parquet(
            output / f"{name}.parquet", compression="zstd", index=False
        )
    finalize_pearson_comparison(pd.DataFrame(pearson), valid, monthly_path, output)
    seasonal_external_validation(monthly_path, metadata, nodes, output, inputs=inputs)
    pd.read_parquet(output / "seasonal_reconstruction.parquet").to_csv(
        output / "seasonal_reconstruction_summary.csv", index=False
    )
    return output


MATCHING_BALANCE_COLUMNS = (
    "covariate",
    "match_set_count",
    "eligible_node_count",
    "eligible_node_sd",
    "postmatch_smd",
    "absolute_postmatch_smd",
    "mean_absolute_set_difference",
    "median_absolute_set_difference",
    "p90_absolute_set_difference",
)


def summarize_endpoint_matching_balance(
    pair_table: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    covariates: Sequence[str] = PHYSICAL_HISTORY_COLUMNS,
) -> pd.DataFrame:
    """Balance of the matched endpoints, in within-city standard deviations."""

    required_pairs = {"match_set_id", "is_edge", "target"}
    missing = sorted(required_pairs.difference(pair_table.columns))
    if missing:
        if pair_table.empty:
            return pd.DataFrame(columns=MATCHING_BALANCE_COLUMNS)
        raise ValueError(f"matched-pair table lacks columns: {missing}")
    required_nodes = {"cell_id", *[str(value) for value in covariates]}
    missing = sorted(required_nodes.difference(nodes.columns))
    if pair_table.empty:
        return pd.DataFrame(columns=MATCHING_BALANCE_COLUMNS)

    node_ids = nodes["cell_id"].astype(str)
    pairs = pair_table.loc[:, ["match_set_id", "is_edge", "target"]].copy()
    pairs["target"] = pairs["target"].astype(str)
    pairs["is_edge"] = pd.to_numeric(pairs["is_edge"], errors="coerce")
    records: list[dict[str, object]] = []
    for covariate in [str(value) for value in covariates]:
        values = pd.to_numeric(nodes[covariate], errors="coerce")
        finite = np.isfinite(values.to_numpy(dtype=float))
        if not finite.any():
            continue
        centre = float(values.loc[finite].mean())
        scale = float(values.loc[finite].std(ddof=0))
        standardized = (
            (values - centre) / scale
            if np.isfinite(scale) and scale > 1e-12
            else pd.Series(np.zeros(len(values), dtype=float), index=values.index)
        )
        lookup = pd.Series(standardized.to_numpy(float), index=node_ids).to_dict()
        working = pairs.copy()
        working["target_z"] = working["target"].map(lookup)
        working = working.loc[np.isfinite(working["target_z"])].copy()
        differences: list[float] = []
        for _, group in working.groupby("match_set_id", sort=False):
            edge = group.loc[group["is_edge"].eq(1), "target_z"]
            controls = group.loc[group["is_edge"].eq(0), "target_z"]
            if len(edge) != 1 or controls.empty:
                continue
            differences.append(float(edge.iloc[0] - controls.mean()))
        if not differences:
            continue
        difference = np.asarray(differences, dtype=float)
        postmatch = float(np.mean(difference))
        absolute = np.abs(difference)
        records.append(
            {
                "covariate": covariate,
                "match_set_count": int(len(difference)),
                "eligible_node_count": int(finite.sum()),
                "eligible_node_sd": scale,
                "postmatch_smd": postmatch,
                "absolute_postmatch_smd": abs(postmatch),
                "mean_absolute_set_difference": float(np.mean(absolute)),
                "median_absolute_set_difference": float(np.median(absolute)),
                "p90_absolute_set_difference": float(np.quantile(absolute, 0.90)),
            }
        )
    return pd.DataFrame.from_records(records, columns=MATCHING_BALANCE_COLUMNS)


# Regional distance profiles --------------------------------------------------
def distance_group_curves(values, labels, levels):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([np.nanmedian(values[labels == g], axis=0) for g in levels])


def distance_group_profiles(city, by_bin, *, output=None):
    destination = Path(output or RESULTS / "distance_profiles")
    destination.mkdir(parents=True, exist_ok=True)
    metadata = city.drop_duplicates("city_id").set_index("city_id")
    eligible = by_bin.loc[by_bin.eligible].copy()
    frame = eligible.groupby(
        ["city_id", "unit", "bin_index"], as_index=False
    ).enrichment.median()
    wide = {
        u: frame.loc[frame.unit.eq(u)]
        .pivot(index="city_id", columns="bin_index", values="enrichment")
        .reindex(columns=range(9))
        for u in ["scaled", "km"]
    }
    ids = wide["scaled"].index.intersection(wide["km"].index)
    members = ids[metadata.loc[ids, "world_region"].notna()]
    labels = metadata.loc[members, "world_region"].astype(str).to_numpy()
    levels = sorted(np.unique(labels))
    curve_rows = []
    for unit in ["scaled", "km"]:
        x = wide[unit].loc[members].to_numpy(float)
        counts = np.array([np.isfinite(x[labels == g]).sum(axis=0) for g in levels])
        med = distance_group_curves(x, labels, levels)
        for j, g in enumerate(levels):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q = np.nanquantile(x[labels == g], [0.25, 0.75], axis=0)
            for b in range(9):
                curve_rows.append(
                    dict(
                        cohort="city_median",
                        grouping="world_region",
                        group=g,
                        unit=unit,
                        bin_index=b,
                        median=med[j, b],
                        q25=q[0, b],
                        q75=q[1, b],
                        n=int(counts[j, b]),
                        group_cities=int(np.sum(labels == g)),
                    )
                )
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(destination / "group_curves.csv", index=False)
    return curves


def extract_outcome_levels(
    frame: pd.DataFrame,
    *,
    years: Sequence[int],
    value_spec: str,
    valid_spec: str | None = None,
    city_column: str = "city_id",
    cell_column: str = "cell_id",
    year_column: str = "year",
) -> pd.DataFrame:
    """Annual levels of an outcome, one row per city, cell and year.

    ``value_spec`` is a column, or a format such as ``"built_area_{year}"``.
    """

    configured = _configured_years(years)

    wide = "{year}" in str(value_spec)
    if wide:
        value_columns = [str(value_spec).format(year=year) for year in configured]
        if valid_spec is not None and "{year}" in str(valid_spec):
            valid_columns = [str(valid_spec).format(year=year) for year in configured]
        elif valid_spec is not None:
            valid_columns = [str(valid_spec)] * len(configured)
        else:
            valid_columns = []

        identifiers = frame.loc[:, [city_column, cell_column]].copy()
        identifiers[city_column] = identifiers[city_column].astype(str)
        identifiers[cell_column] = identifiers[cell_column].astype(str)
        records: list[pd.DataFrame] = []
        for position, year in enumerate(configured):
            part = identifiers.copy()
            part["year"] = int(year)
            part["outcome_level"] = pd.to_numeric(
                frame[value_columns[position]], errors="coerce"
            ).to_numpy(dtype=float)
            part["valid_share"] = (
                pd.to_numeric(frame[valid_columns[position]], errors="coerce").to_numpy(
                    dtype=float
                )
                if valid_columns
                else 1.0
            )
            records.append(part)
        result = pd.concat(records, ignore_index=True)
    else:
        result = frame.loc[
            pd.to_numeric(frame[year_column], errors="coerce").isin(configured),
            [
                city_column,
                cell_column,
                year_column,
                str(value_spec),
                *([str(valid_spec)] if valid_spec is not None else []),
            ],
        ].copy()
        result = result.rename(
            columns={year_column: "year", str(value_spec): "outcome_level"}
        )
        if valid_spec is not None:
            result = result.rename(columns={str(valid_spec): "valid_share"})
        else:
            result["valid_share"] = 1.0
        result[city_column] = result[city_column].astype(str)
        result[cell_column] = result[cell_column].astype(str)
        result["year"] = pd.to_numeric(result["year"], errors="coerce").astype(int)
        result["outcome_level"] = pd.to_numeric(
            result["outcome_level"], errors="coerce"
        )
        result["valid_share"] = pd.to_numeric(result["valid_share"], errors="coerce")

    result = result.rename(columns={city_column: "city_id", cell_column: "cell_id"})
    result["city_id"] = result["city_id"].astype(str)
    result["cell_id"] = result["cell_id"].astype(str)
    result["year"] = pd.to_numeric(result["year"], errors="raise").astype(int)
    result["outcome_level"] = pd.to_numeric(result["outcome_level"], errors="coerce")
    result["valid_share"] = pd.to_numeric(result["valid_share"], errors="coerce")
    return (
        result.loc[:, ["city_id", "cell_id", "year", "outcome_level", "valid_share"]]
        .sort_values(["city_id", "cell_id", "year"])
        .reset_index(drop=True)
    )


# Common form and link persistence (Figs. 3 and 4) ----------------------------

FORM_MIN_LINKS = 20
FORM_MIN_CELLS = 40
DEGREE_GRID = np.logspace(-1, 1, 60)
FORM_KM_BINS = np.array([0, 2.5, 5, 10, 15, 20, 30, 40, 60, 1e4])
FORM_SCALED_BINS = np.array([0, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1, 3 / 2, 2, 3, 100])
LINK_LENGTH_BINS = np.array(
    [0, 1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1, 3 / 2, 2, 3, 5]
)
RECURRENCE_LENGTH_EDGES = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RECURRENCE_LENGTH_LABELS = [
    "<0.125", "0.125-0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1-1.5", "1.5-2", ">2"
]
SEPARATION_BINS = 24
LAGS = list(range(1, 11))
NO_SHARED_MONTHS = 4
PERIODS = {
    "2012-2018": range(0, 4),
    "2016-2022": range(4, 8),
    "2020-2025": range(8, 11),
}
WORLD_REGIONS = [
    "Central and Southern Asia",
    "Eastern and South-Eastern Asia",
    "Europe",
    "Latin America and the Caribbean",
    "Northern Africa and Western Asia",
    "Northern America",
    "Sub-Saharan Africa",
]


def form_networks(metadata):
    """Valid nonempty networks with at least 20 links."""
    return metadata[
        metadata.status.eq("valid_nonempty") & metadata.n_edges.ge(FORM_MIN_LINKS)
    ].copy()


def ks_distance(a, b):
    """Two sample Kolmogorov Smirnov distance between samples a and b."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, "right") / len(a)
    fb = np.searchsorted(b, grid, "right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def ccdf(x, grid=DEGREE_GRID):
    x = np.sort(np.asarray(x))
    return (1 - np.searchsorted(x, grid, "right") / len(x)).tolist()


def terciles(values, names):
    q = np.quantile(values, [1 / 3, 2 / 3])
    return np.where(
        values <= q[0], names[0], np.where(values <= q[1], names[1], names[2])
    )


def quartiles(values):
    values = np.asarray([v for v in values if np.isfinite(v)])
    return [float(np.quantile(values, q)) for q in (0.25, 0.5, 0.75)]


def degree_form(valid, nodes):
    """Rescaled degree distributions by class and the random graph reference."""
    cols = ["network_id", "world_region", "n_nodes", "n_edges", "window_index", "city_id"]
    linked = nodes.merge(valid[cols], on="network_id")
    linked = linked[linked.degree > 0].copy()
    linked["x"] = linked.degree / linked.groupby("network_id").degree.transform("mean")
    per_network = linked.groupby("network_id").first()
    label = pd.Series(
        terciles(per_network.n_nodes.values, ("small", "medium", "large")),
        index=per_network.index,
    )
    linked["n_nodes_tercile"] = linked.network_id.map(label)
    period = pd.Series(index=range(11), dtype=object)
    for name, windows in PERIODS.items():
        period.loc[list(windows)] = name
    linked["period"] = linked.window_index.map(period)

    out = {"grid": DEGREE_GRID.tolist(), "ccdf_all": ccdf(linked.x), "n_cells": int(len(linked))}
    groupings = {
        "region": "world_region",
        "size": "n_nodes_tercile",
        "period": "period",
    }
    for key, col in groupings.items():
        groups = {str(g): d.x.values for g, d in linked.groupby(col) if len(d) > 2000}
        out["ccdf_" + key] = {g: ccdf(v) for g, v in groups.items()}
        out["n_" + key] = {g: int(len(v)) for g, v in groups.items()}
        names = list(groups)
        out["ks_" + key + "_max"] = (
            max(ks_distance(groups[a], groups[b]) for a, b in combinations(names, 2))
            if len(names) > 1
            else None
        )
    # random graph reference: Poisson degrees conditioned on at least one link,
    # with the mean degree of each network, weighted by its linked cells
    per_network = linked.groupby("network_id").degree.agg(["mean", "size"])
    weights = per_network["size"].to_numpy(float)
    thresholds = np.array([1.0, 2.0, 3.0, 4.0])
    null_ccdf = np.zeros(len(DEGREE_GRID))
    null_tail = np.zeros(len(thresholds))
    for mean, weight in zip(per_network["mean"], weights):
        null_ccdf += weight * linked_poisson_ccdf(mean, DEGREE_GRID)
        null_tail += weight * linked_poisson_ccdf(mean, thresholds)
    out["ccdf_null"] = (null_ccdf / weights.sum()).tolist()
    out["tail"] = {t: float((linked.x > t).mean()) for t in (1, 2, 3, 4)}
    out["tail_null"] = {
        int(t): float(v / weights.sum()) for t, v in zip(thresholds, null_tail)
    }
    return out


def linked_poisson_ccdf(mean, x):
    """Fraction above x times the mean for a Poisson degree conditioned on K >= 1.

    The Poisson rate is chosen so that the conditioned mean equals ``mean``,
    the mean degree of the linked cells of a network.
    """
    x = np.asarray(x, float)
    if mean <= 1 + 1e-12:
        return (x < 1).astype(float)
    rate = brentq(lambda r: r / -np.expm1(-r) - mean, 1e-12, mean + 50)
    return poisson.sf(np.floor(np.maximum(x * mean, 0)), rate) / -np.expm1(-rate)


def separation_profile(dp, de, scale, bins):
    """log10 relative connection probability by bin of separation over scale."""
    cp, _ = np.histogram(dp / scale, bins)
    ce, _ = np.histogram(de / scale, bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = (ce / len(de)) / (cp / len(dp))
    eps[(cp < 10) | (ce == 0)] = np.nan
    return np.log10(eps)


def distance_form(valid, nodes, edges):
    """Collapse of city distance profiles in kilometres and city scales."""
    vv = valid[valid.n_nodes >= FORM_MIN_CELLS]
    xy = {k: g for k, g in nodes[nodes.network_id.isin(vv.network_id)].groupby("network_id")}
    ed = {k: g for k, g in edges[edges.network_id.isin(vv.network_id)].groupby("network_id")}
    rows = []
    for nid, row in vv.set_index("network_id").iterrows():
        g = xy[nid]
        P = g[["x_km", "y_km"]].values
        idx = {c: i for i, c in enumerate(g.cell_id)}
        d = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2))
        dp = d[np.triu_indices(len(P), 1)]
        e = ed[nid]
        de = np.array([d[idx[s], idx[t]] for s, t in zip(e.source, e.target)])
        rows.append((row.city_id, row.world_region, np.median(dp), dp, de))
    out = {}
    units = [
        ("km", lambda D: 1.0, FORM_KM_BINS),
        ("scaled", lambda D: D, FORM_SCALED_BINS),
    ]
    for key, scale_of, bins in units:
        M = pd.DataFrame([separation_profile(dp, de, scale_of(D), bins) for _, _, D, dp, de in rows])
        M["city"] = [r[0] for r in rows]
        M["region"] = [r[1] for r in rows]
        C = M.drop(columns="region").groupby("city").median()
        region = M.groupby("city").region.first()
        master = C.median(0)
        R = C - master
        finite = np.isfinite(C.values)
        r2 = 1 - np.nanvar(R.values[finite]) / np.nanvar(C.values[finite])
        centres = np.sqrt(bins[:-1] * bins[1:])
        centres[0] = bins[1] / 2
        centres[-1] = 1.5 * bins[-2]
        out[key] = {
            "bins": bins.tolist(),
            "centres": centres.tolist(),
            "master": master.tolist(),
            "q25": C.quantile(0.25).tolist(),
            "q75": C.quantile(0.75).tolist(),
            "resid_iqr": (R.quantile(0.75) - R.quantile(0.25)).tolist(),
            "R2": float(r2),
            "ncity": int(len(C)),
            "region_medians": {r: C[region == r].median().tolist() for r in WORLD_REGIONS},
        }
    return out


def persistence_analysis(valid, nodes, edges):
    """Recurrence of links between windows of a city against the distance-matched baseline.

    Windows at most ten years apart with at least 20 links on their common cells
    are compared, and links of windows four or more years apart by length.
    """
    v = valid.set_index("network_id")
    kept = nodes[nodes.network_id.isin(v.index)]
    cells = {k: set(g.cell_id) for k, g in kept.groupby("network_id")}
    xy = {k: dict(zip(g.cell_id, zip(g.x_km, g.y_km))) for k, g in kept.groupby("network_id")}
    e = edges[edges.network_id.isin(v.index)]
    links = {
        k: {tuple(sorted((s, t))): w for s, t, w in zip(g.source, g.target, g.weight)}
        for k, g in e.groupby("network_id")
    }
    scale = v.median_pair_distance_km

    def restricted(nid, common):
        return {p: w for p, w in links[nid].items() if p[0] in common and p[1] in common}

    pair_rows, length_rows = [], []
    for city, g in v.groupby("city_id"):
        g = g.sort_values("window_index")
        ids = list(g.index)
        wi = list(g.window_index)
        for a, b in combinations(range(len(ids)), 2):
            lag = wi[b] - wi[a]
            if lag > 10:
                continue
            common = cells[ids[a]] & cells[ids[b]]
            L1, L2 = restricted(ids[a], common), restricted(ids[b], common)
            E1, E2 = len(L1), len(L2)
            if E1 < FORM_MIN_LINKS or E2 < FORM_MIN_LINKS:
                continue
            inter = len(set(L1) & set(L2))
            jac = inter / (E1 + E2 - inter)
            cl = sorted(common)
            P = np.array([xy[ids[a]][c] for c in cl])
            iu = np.triu_indices(len(cl), 1)
            D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))[iu]
            key = {(cl[i], cl[j]): k for k, (i, j) in enumerate(zip(*iu))}
            q = np.quantile(D, np.linspace(0, 1, SEPARATION_BINS + 1))
            q[-1] += 1e-9
            binof = np.clip(np.searchsorted(q, D, side="right") - 1, 0, SEPARATION_BINS - 1)
            Ob = np.bincount(binof, minlength=SEPARATION_BINS).astype(float)
            k1 = np.array([key[p] for p in L1])
            k2 = np.array([key[p] for p in L2])
            c1 = np.bincount(binof[k1], minlength=SEPARATION_BINS)
            c2 = np.bincount(binof[k2], minlength=SEPARATION_BINS)
            overlap = float(np.sum(np.where(Ob > 0, c1 * c2 / np.maximum(Ob, 1), 0.0)))
            baseline = overlap / (E1 + E2 - overlap)
            pair_rows.append((city, g.world_region.iloc[0], lag, jac, baseline))
            if lag < NO_SHARED_MONTHS:
                continue
            # recurrence of the earlier window's links by length, against the
            # baseline probability c2_b / O_b of their separation bin
            length_bin = np.digitize(D / scale[ids[a]], RECURRENCE_LENGTH_EDGES)
            p2 = np.where(Ob > 0, c2 / np.maximum(Ob, 1), 0.0)
            recurs = np.isin(k1, k2)
            for k in range(len(RECURRENCE_LENGTH_LABELS)):
                m = length_bin[k1] == k
                if m.sum():
                    length_rows.append(
                        (lag, k, int(m.sum()), int(recurs[m].sum()), float(p2[binof[k1[m]]].sum()))
                    )
    pairs = pd.DataFrame(pair_rows, columns=["city", "region", "lag", "jac", "null_dist"])
    by_length = pd.DataFrame(length_rows, columns=["lag", "length_bin", "links", "recur", "expected"])

    city_lag = pairs.groupby(["city", "lag"]).agg(
        jac=("jac", "median"), null_dist=("null_dist", "median")
    ).reset_index()
    base = city_lag[city_lag.lag == 1].set_index("city").jac
    city_lag["norm"] = city_lag.jac / city_lag.city.map(base)
    region = pairs.groupby("city").region.first()
    city_lag["region"] = city_lag.city.map(region)

    def per_lag(series):
        return [float(series.get(lag, np.nan)) for lag in LAGS]

    out = {"lag": LAGS, "min_links": FORM_MIN_LINKS}
    by_lag = city_lag.groupby("lag")
    out["jac_med"] = per_lag(by_lag.jac.median())
    out["jac_q25"] = per_lag(by_lag.jac.quantile(0.25))
    out["jac_q75"] = per_lag(by_lag.jac.quantile(0.75))
    out["null_dist_med"] = per_lag(by_lag.null_dist.median())
    out["ratio_dist_by_lag"] = per_lag(
        city_lag.assign(r=city_lag.jac / city_lag.null_dist).groupby("lag").r.median()
    )
    out["norm_med"] = per_lag(by_lag.norm.median())
    out["norm_q25"] = per_lag(by_lag.norm.quantile(0.25))
    out["norm_q75"] = per_lag(by_lag.norm.quantile(0.75))
    out["norm_region"] = {
        r: per_lag(city_lag[city_lag.region == r].groupby("lag").norm.median())
        for r in WORLD_REGIONS
    }
    far = city_lag[city_lag.lag >= NO_SHARED_MONTHS].groupby("city").agg(
        jac=("jac", "median"), null_dist=("null_dist", "median")
    )
    ratio = far.jac / far.null_dist
    out["ncity_lag4plus"] = int(len(far))
    out["jac_lag4plus_med"] = float(far.jac.median())
    out["null_dist_lag4plus_med"] = float(far.null_dist.median())
    out["ratio_dist_lag4plus_all"] = float(ratio.median())
    out["ratio_dist_lag4plus_q"] = quartiles(ratio)
    out["share_above_dist_lag4plus"] = float((far.jac > far.null_dist).mean())
    out["ratio_dist_lag4plus_by_region"] = {
        r: float(ratio[far.index.map(region) == r].median()) for r in WORLD_REGIONS
    }
    out["ncity_pairs"] = int(city_lag.city.nunique())

    length = by_length.groupby("length_bin")[["links", "recur", "expected"]].sum()
    length["label"] = [RECURRENCE_LENGTH_LABELS[k] for k in length.index]
    length["observed"] = length.recur / length.links
    length["baseline"] = length.expected / length.links
    length["ratio"] = length.recur / length.expected
    out["recurrence_by_length"] = length.reset_index().to_dict("records")

    # persistent links are present again four years later on the common cells
    pers_rows, length_p, length_t = [], [], []
    for city, g in v.groupby("city_id"):
        g = g.sort_values("window_index")
        by_window = dict(zip(g.window_index, g.index))
        n_links = n_pers = 0
        lp, lt, wp, wt = [], [], [], []
        for w, nid in by_window.items():
            later = by_window.get(w + NO_SHARED_MONTHS)
            if later is None:
                continue
            common = cells[nid] & cells[later]
            L1, L2 = restricted(nid, common), restricted(later, common)
            if len(L1) < FORM_MIN_LINKS or len(L2) < FORM_MIN_LINKS:
                continue
            pos = xy[nid]
            for p, weight in L1.items():
                (x1, y1), (x2, y2) = pos[p[0]], pos[p[1]]
                length_ = np.hypot(x1 - x2, y1 - y2) / scale[nid]
                n_links += 1
                if p in L2:
                    n_pers += 1
                    lp.append(length_)
                    wp.append(weight)
                else:
                    lt.append(length_)
                    wt.append(weight)
        if n_pers == 0:
            continue
        pers_rows.append(
            (city, g.world_region.iloc[0], n_links, n_pers,
             np.median(lp), np.median(lt) if lt else np.nan,
             np.median(wp), np.median(wt) if wt else np.nan)
        )
        length_p.extend(lp)
        length_t.extend(lt)
    pers = pd.DataFrame(
        pers_rows,
        columns=["city", "region", "n_links", "n_pers", "L_pers", "L_tr", "w_pers", "w_tr"],
    )
    fraction = pers.n_pers / pers.n_links
    out["share_pers_q"] = quartiles(fraction)
    out["share_pers_region"] = {
        r: float(fraction[pers.region == r].median()) for r in sorted(pers.region.unique())
    }
    out["Lp_med"] = float(pers.L_pers.median())
    out["Lt_med"] = float(pers.L_tr.median())
    out["Lp_lt_Lt_share"] = float((pers.L_pers < pers.L_tr).mean())
    out["wp_gt_wt_share"] = float((pers.w_pers > pers.w_tr).mean())
    out["ncity_pers"] = int(len(pers))
    out["Lbins"] = LINK_LENGTH_BINS.tolist()
    out["L_pers_hist"] = np.histogram(length_p, LINK_LENGTH_BINS, density=True)[0].tolist()
    out["L_tr_hist"] = np.histogram(length_t, LINK_LENGTH_BINS, density=True)[0].tolist()
    return out, pairs, pers, length.reset_index()


def run_form_analyses(network_directory=None, output=None):
    """Write the common form and persistence results behind Figs. 3 and 4."""
    output = Path(output or RESULTS)
    metadata, nodes, edges = load_network_tables(network_directory)
    valid = form_networks(metadata)
    write_values(output / "common_form/degree.csv", degree_form(valid, nodes))
    write_values(output / "common_form/distance.csv", distance_form(valid, nodes, edges))
    summary, pairs, cities, by_length = persistence_analysis(valid, nodes, edges)
    write_values(output / "persistence/persistence.csv", summary)
    pairs.to_csv(output / "persistence/window_pairs.csv", index=False)
    cities.to_csv(output / "persistence/cities.csv", index=False)
    by_length.to_csv(output / "persistence/recurrence_by_length.csv", index=False)
    return output


def form_estimates(results=None):
    """Reported quantities of Figs. 3 and 4."""
    results = Path(results or RESULTS)
    degree = read_values(results / "common_form/degree.csv")
    distance = read_values(results / "common_form/distance.csv")
    persistence = read_values(results / "persistence/persistence.csv")
    groupings = ["region", "size", "period"]
    far = range(NO_SHARED_MONTHS - 1, len(LAGS))
    form = dict(
        ks_region_max=degree["ks_region_max"],
        ks_largest=max(degree[f"ks_{key}_max"] for key in groupings),
        tail_3=degree["tail"]["3"],
        tail_3_null=degree["tail_null"]["3"],
        tail_3_ratio=degree["tail"]["3"] / degree["tail_null"]["3"],
        tail_4=degree["tail"]["4"],
        tail_4_null=degree["tail_null"]["4"],
        r2_km=distance["km"]["R2"],
        r2_scaled=distance["scaled"]["R2"],
        profile_cities=distance["scaled"]["ncity"],
        enrichment_first_eighth=10 ** distance["scaled"]["master"][0],
        enrichment_half_to_three_quarters=10 ** distance["scaled"]["master"][4],
    )
    persist = {
        key: persistence[key]
        for key in [
            "ncity_lag4plus", "jac_lag4plus_med", "null_dist_lag4plus_med",
            "ratio_dist_lag4plus_all", "ratio_dist_lag4plus_q", "share_above_dist_lag4plus",
            "ratio_dist_lag4plus_by_region", "share_pers_q", "share_pers_region", "Lp_med",
            "Lt_med", "Lp_lt_Lt_share", "wp_gt_wt_share", "ncity_pers",
            "recurrence_by_length",
        ]
    }
    persist.update(
        jaccard_lag4plus=[min(persistence["jac_med"][i] for i in far),
                          max(persistence["jac_med"][i] for i in far)],
        null_dist_by_lag=persistence["null_dist_med"],
        ratio_dist_lag4=persistence["ratio_dist_by_lag"][NO_SHARED_MONTHS - 1],
        ratio_dist_lag10=persistence["ratio_dist_by_lag"][-1],
        ratio_dist_minimum=min(persistence["ratio_dist_by_lag"][i] for i in far),
        relative_lag4plus=[min(persistence["norm_med"][i] for i in far),
                           max(persistence["norm_med"][i] for i in far)],
    )
    return dict(common_form=form, persistence=persist)


def text_estimates():
    """Calculate the quantitative results reported in the text."""
    quantities = {}

    def record(name, value):
        quantities[name] = float(value)

    record(
        "functional_positive_country_fraction",
        functional_positive_fraction(prepared("functional_city_levels.parquet")),
    )
    pearson = prepared("pearson_comparison.csv")
    defined = pearson[pearson.mdl_edges.gt(0) & pearson.rho_star.notna()]
    record("pearson_defined_nonempty", len(defined))
    record("pearson_empty_networks", pearson.mdl_edges.eq(0).sum())
    record("pearson_median_cutoff", defined.rho_star.median())
    for i, quantile in enumerate([0.25, 0.75]):
        record(f"pearson_cutoff_quartile_{i}", defined.rho_star.quantile(quantile))
    for i, quantile in [(0, 0.25), (2, 0.75)]:
        record(
            f"pearson_density_ratio_quartile_{i}", defined.density_ratio.quantile(quantile)
        )
    scores = prepared("distance_heldout_scores.parquet")
    scores = scores.groupby(["city_id", "window_index", "model"])[
        ["log_likelihood", "test_pairs"]
    ].sum()
    score = (1000 * scores.log_likelihood / scores.test_pairs).unstack("model")
    gain = (score.power - score.exponential).groupby("city_id").median()
    record("heldout_median_gain", gain.median())
    record("heldout_power_better_fraction", (gain > 1e-4).mean())
    record("heldout_cities", len(gain))
    record("heldout_networks", len(score))
    rebuilt = prepared("seasonal_reconstruction_summary.csv")
    for variant in ["random3", "top3"]:
        group = rebuilt[rebuilt.window_index.eq(10) & rebuilt.variant.eq(variant)]
        actual = {
            "cities": len(group),
            "nonempty_fraction": group.edges.gt(0).mean(),
            "median_edges": group.edges.median(),
            "median_native_edges": group.native_edges.median(),
            "native_edge_overlap_fraction_pooled": group.native_edge_overlap.sum()
            / group.native_edges.sum(),
        }
        for field, value in actual.items():
            record(f"seasonal_w10_{variant}_{field}", value)

    variants = prepared("seasonal_validation_city_effects.parquet")
    baseline = prepared("functional_city_effects.parquet").rename(
        columns={"city_effect": "baseline_effect"}
    )
    physical = prepared("io_lulc_built_capped_city_origin_effects.parquet")
    physical = physical[["city_id", "origin_year", "city_effect"]].rename(
        columns={"city_effect": "baseline_effect"}
    )
    fields = ["estimate", "ci_low", "ci_high", "country_count"]
    for variant in ["top3", "random3"]:
        group = variants[variants.variant.eq(variant)]
        functional = group[group.test.eq("functional")]
        for relation, part in functional.groupby("relation_type"):
            summary = country_block_bootstrap(
                part, effect_column="city_effect", draws=2000, seed=20260915
            )
            for field in fields:
                record(
                    f"seasonal_{variant}_functional_{relation}_{field}",
                    summary[field],
                )
        part = group[group.test.eq("physical")]
        summary = aggregate_repeated_origin_effects(
            part,
            effect_column="city_effect",
            expected_origins=[2017, 2018, 2019],
            draws=2000,
            seed=20260915,
        ).pooled
        for field in fields:
            record(f"seasonal_{variant}_physical_{field}", summary[field])

        common = functional.merge(
            baseline, on=["city_id", "relation_type"], validate="one_to_one"
        )
        common["paired_difference"] = common.city_effect - common.baseline_effect
        for relation, part in common.groupby("relation_type"):
            record(f"seasonal_paired_{variant}_{relation}_cities", len(part))
            for effect in ["baseline_effect", "city_effect", "paired_difference"]:
                summary = country_block_bootstrap(
                    part, effect_column=effect, draws=2000, seed=20260915
                )
                for field in fields:
                    record(
                        f"seasonal_paired_{variant}_{relation}_{effect}_{field}",
                        summary[field],
                    )
        common = group[group.test.eq("physical")].merge(
            physical, on=["city_id", "origin_year"], validate="one_to_one"
        )
        common["paired_difference"] = common.city_effect - common.baseline_effect
        record(f"seasonal_paired_{variant}_physical_city_origins", len(common))
        for effect in ["baseline_effect", "city_effect", "paired_difference"]:
            summary = aggregate_repeated_origin_effects(
                common,
                effect_column=effect,
                expected_origins=[2017, 2018, 2019],
                draws=2000,
                seed=20260915,
            ).pooled
            for field in fields:
                record(
                    f"seasonal_paired_{variant}_physical_{effect}_{field}",
                    summary[field],
                )
    return quantities


def reproduce_prepared_analyses(output=None, *, network_directory=None, results=None):
    """Write the analysis tables, country contrasts and numerical results of the text."""
    output = Path(output or RESULTS)
    output.mkdir(parents=True, exist_ok=True)
    metadata, _, _ = load_network_tables(network_directory)
    valid = metadata[metadata.status.str.startswith("valid")]
    estimates = {
        "country_contrasts": reproduce_external_summaries(),
        "text": text_estimates(),
        "networks": {
            "valid": len(valid),
            "empty": int(valid.status.eq("valid_empty").sum()),
            "link_instances": int(valid.n_edges.sum()),
            "cities_with_all_windows": int(valid.groupby("city_id").size().eq(11).sum()),
        },
        "selection": selection_summary(prepared("same_selection_panel.parquet")),
        **form_estimates(results),
    }
    write_values(output / "estimates.csv", estimates)
    regional_regressions(prepared("city_covariate_panel.csv")).to_csv(
        output / "regional_regressions.csv", index=False
    )
    return reproduce_tables(output, results=results, contrasts=estimates["country_contrasts"])


def export_figure_inputs(
    primary,
    sensitivities,
    profiles,
    *,
    network_directory=None,
    output=None,
):
    """Assemble the figure inputs from completed runs."""
    import shutil

    primary, sensitivities, profiles = map(Path, [primary, sensitivities, profiles])
    output = Path(output or RESULTS / "figure_inputs")
    if output.resolve() in {
        primary.resolve(),
        sensitivities.resolve(),
        profiles.resolve(),
        PREPARED.resolve(),
    }:
        raise ValueError(
            "Figure inputs must be written to a separate output directory."
        )
    output.mkdir(parents=True, exist_ok=True)

    def copy(directory, name, destination=None):
        shutil.copy2(directory / name, output / (destination or name))

    copy(PREPARED, "bootstrap_random_states.csv")
    for name in [
        "city_covariate_panel.csv",
        "model_display_summary.csv",
        "distance_kernel_fits.parquet",
        "distance_heldout_scores.parquet",
        "distance_city_window_bins.parquet",
        "distance_groups.parquet",
    ]:
        copy(primary, name)
    for name in [
        "pearson_comparison.csv",
        "seasonal_reconstruction_summary.csv",
        "seasonal_validation_city_effects.parquet",
    ]:
        copy(sensitivities, name)
    copy(profiles, "group_curves.csv", "distance_group_curves.csv")
    metadata, _, _ = load_network_tables(network_directory)
    functional_levels = (
        pd.read_parquet(primary / "functional_matches.parquet")
        .groupby(["city_id", "window_index", "relation_type"], as_index=False)[
            ["connected_similarity", "matched_similarity", "difference"]
        ]
        .mean()
    )
    functional_levels = functional_levels.merge(
        metadata[["city_id", "country_iso3"]].drop_duplicates("city_id"),
        on="city_id",
        validate="many_to_one",
    )
    functional_levels.to_parquet(
        output / "functional_city_levels.parquet", compression="zstd", index=False
    )
    functional = pd.read_parquet(primary / "functional_city_effects.parquet")
    functional[functional.window_index.eq(10)][
        ["city_id", "relation_type", "city_effect"]
    ].to_parquet(
        output / "functional_city_effects.parquet", compression="zstd", index=False
    )
    physical = pd.read_parquet(primary / "physical_city_effects.parquet")
    for source, group in physical.groupby("source"):
        group.to_parquet(
            output / f"{source}_city_origin_effects.parquet",
            compression="zstd",
            index=False,
        )
    pd.read_parquet(primary / "prior_adjusted_city_effects.parquet").to_csv(
        output / "preorigin_coherence_city_effects.csv", index=False
    )
    balance = pd.read_csv(primary / "matching_balance.csv")
    balance[balance.source.eq("io_lulc_built_capped")].to_csv(
        output / "matching_balance.csv", index=False
    )
    selection = pd.read_parquet(sensitivities / "selection_ablation.parquet")
    fields = ["n_edges", "participation", "reach", "groups"]
    wide = selection.pivot(index="city_id", columns="variant", values=fields)
    wide.columns = [f"{variant}_{field}" for field, variant in wide.columns]
    wide.reset_index().to_parquet(
        output / "same_selection_panel.parquet", compression="zstd", index=False
    )
    return output


def main():
    global PREPARED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure-inputs",
        action="store_true",
        help="assemble the figure inputs from completed analysis runs",
    )
    parser.add_argument(
        "--profile-results",
        type=Path,
        default=RESULTS / "distance_profiles",
        help="--distance-profiles output read by --figure-inputs",
    )
    parser.add_argument(
        "--distance-profiles",
        action="store_true",
        help="recompute the regional distance profiles (Fig. S3)",
    )
    parser.add_argument(
        "--prepared",
        nargs="?",
        const=PREPARED,
        type=Path,
        help="recompute summaries and tables from a prepared directory (default: bundled)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="recompute primary scientific analyses from the bundled inputs",
    )
    parser.add_argument(
        "--form",
        action="store_true",
        help="rescaled degrees, distance profiles and link persistence (Figs. 3 and 4)",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="common form and persistence results read by --prepared",
    )
    parser.add_argument(
        "--sensitivities",
        action="store_true",
        help="rebuild the networks under the alternative selection rules and the seasonal test",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DATA / "inputs",
        help="input directory; the --all output for --distance-profiles and --figure-inputs",
    )
    parser.add_argument(
        "--monthly",
        type=Path,
        help="observed monthly input used to construct the selected networks",
    )
    parser.add_argument("--networks", type=Path, help="network tables (default: released)")
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="parallel cities for sensitivity reconstructions (default: 4)",
    )
    parser.add_argument(
        "--sensitivity-results",
        type=Path,
        default=RESULTS / "network_sensitivities",
        help="--sensitivities output read by --figure-inputs",
    )
    parser.add_argument("--output", type=Path, help="output directory")
    args = parser.parse_args()
    if args.prepared:
        PREPARED = args.prepared
    if args.figure_inputs:
        print(
            export_figure_inputs(
                args.inputs,
                args.sensitivity_results,
                args.profile_results,
                network_directory=args.networks,
                output=args.output,
            )
        )
    if args.prepared:
        reproduce_prepared_analyses(
            args.output, network_directory=args.networks, results=args.results
        )
        print("Recomputed the analysis tables, country contrasts and estimates.")
    if args.all:
        print(
            run_full_analyses(
                args.inputs,
                network_directory=args.networks,
                monthly_path=args.monthly,
                output=args.output,
            )
        )
    if args.sensitivities:
        print(
            run_network_sensitivities(
                (
                    args.monthly or (args.inputs / "monthly_radiance.parquet")
                    if args.monthly
                    or (args.inputs / "monthly_radiance.parquet").is_file()
                    else DATA / "observations/monthly_radiance.parquet"
                ),
                network_directory=args.networks,
                inputs=args.inputs,
                output=args.output,
                jobs=args.jobs,
            )
        )
    if args.distance_profiles:
        distance_group_profiles(
            (
                pd.read_parquet(args.inputs / "distance_groups.parquet")
                if (args.inputs / "distance_groups.parquet").is_file()
                else prepared("distance_groups.parquet")
            ),
            (
                pd.read_parquet(args.inputs / "distance_city_window_bins.parquet")
                if (args.inputs / "distance_city_window_bins.parquet").is_file()
                else prepared("distance_city_window_bins.parquet")
            ),
            output=args.output,
        )
    if args.form:
        print(run_form_analyses(args.networks, args.output))
    if not (
        args.prepared
        or args.all
        or args.sensitivities
        or args.distance_profiles
        or args.figure_inputs
        or args.form
    ):
        parser.print_help()


if __name__ == "__main__":
    main()
