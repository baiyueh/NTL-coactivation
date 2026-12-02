"""Nighttime-light preprocessing and RMI-MDL network construction."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from math import ceil, floor

import h3
import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import gammaln
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WINDOWS = [
    (f"w{w:02d}_{2012+w}_{2015+w}", f"{2012+w}-01-01", f"{2015+w}-12-31")
    for w in range(11)
]


def flatten(value, name=""):
    """Rows of (name, value) for every entry of nested results.

    Keys are joined by ``/`` and list positions are written ``[i]``.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from flatten(item, f"{name}/{key}" if name else str(key))
    elif isinstance(value, (list, tuple, np.ndarray)):
        for index, item in enumerate(value):
            yield from flatten(item, f"{name}[{index}]")
    else:
        yield name, value.item() if isinstance(value, np.generic) else value


def write_values(path, values):
    """Write nested results as a table of named values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names, entries = zip(*flatten(values))
    pd.DataFrame({"quantity": names, "value": pd.Series(entries, dtype=object)}).to_csv(
        path, index=False
    )


def read_values(path):
    """Read a table written by write_values back into nested results."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    root = {}
    for name, text in zip(table.quantity, table.value):
        steps = []
        for part in name.split("/"):
            key, *positions = part.replace("]", "").split("[")
            steps += [key, *map(int, positions)]
        if re.fullmatch(r"-?\d+", text):
            value = int(text)
        else:
            try:
                value = float(text)
            except ValueError:
                value = text
        node = root
        for step, following in zip(steps, steps[1:] + [None]):
            child = [] if isinstance(following, int) else {}
            if isinstance(step, int):
                if step == len(node):
                    node.append(value if following is None else child)
                node = node[step]
            else:
                if following is None:
                    node[step] = value
                else:
                    node = node.setdefault(step, child)
    return root


def read_city_monthly(path, city_id):
    """Read a city's row groups without loading the global archive."""
    columns = ["city_id", "analysis_cell_id", "month", "ntl_raw", "usable_fscte"]
    pf = pq.ParquetFile(path)
    columns = [c for c in columns if c in pf.schema_arrow.names]
    ci = pf.schema_arrow.names.index("city_id")
    groups = []
    for i in range(pf.num_row_groups):
        s = pf.metadata.row_group(i).column(ci).statistics
        if s is None or str(s.min) <= city_id <= str(s.max):
            groups.append(i)
    rows = pf.read_row_groups(groups, columns=columns, use_threads=False).to_pandas()
    return rows.loc[rows.city_id.astype(str).eq(city_id)].copy()


@dataclass(frozen=True)
class CityRadiancePanel:
    city_id: str
    cell_ids: tuple[str, ...]
    months: pd.DatetimeIndex
    radiance: np.ndarray
    observed_coverage: np.ndarray


def build_city_radiance_panel(
    city_rows,
    *,
    start,
    end,
    min_cell_month_coverage=0.85,
    interpolate_limit_months=2,
    min_city_cells=8,
):
    """Monthly radiance of the cells of one window, short interior gaps interpolated.

    Coverage is counted before filling, and endpoints are not extrapolated.
    """
    required = {"city_id", "analysis_cell_id", "month", "ntl_raw"}
    work = city_rows[list(required | ({"usable_fscte"} & set(city_rows)))].copy()
    work["month"] = pd.to_datetime(work.month).dt.to_period("M").dt.to_timestamp()
    work = work.loc[work.month.between(pd.Timestamp(start), pd.Timestamp(end))]
    if "usable_fscte" in work:
        work = work.loc[work.usable_fscte.fillna(False).astype(bool)]
    cities = work.city_id.astype(str).unique()
    if len(cities) != 1:
        raise ValueError("exactly one city with usable observations is required")
    months = pd.date_range(start, end, freq="MS")
    work["analysis_cell_id"] = work.analysis_cell_id.astype(str)
    work["ntl_raw"] = pd.to_numeric(work.ntl_raw, errors="coerce")
    if work.duplicated(["analysis_cell_id", "month"]).any():
        work = work.groupby(
            ["city_id", "analysis_cell_id", "month"], as_index=False
        ).ntl_raw.mean()
    pivot = work.pivot(
        index="analysis_cell_id", columns="month", values="ntl_raw"
    ).reindex(columns=months)
    coverage = pivot.notna().mean(axis=1)
    pivot = pivot.loc[coverage.ge(min_cell_month_coverage)].sort_index()
    if interpolate_limit_months > 0:
        pivot = pivot.interpolate(
            axis=1, method="linear", limit=interpolate_limit_months, limit_area="inside"
        )
    pivot = pivot.dropna(axis=0, how="any")
    if len(pivot) < min_city_cells:
        raise ValueError(
            f"only {len(pivot)} complete cells remain; minimum is {min_city_cells}"
        )
    values = pivot.to_numpy(float)
    return CityRadiancePanel(
        str(cities[0]),
        tuple(pivot.index.astype(str)),
        months,
        values,
        coverage.reindex(pivot.index).to_numpy(float),
    )


def residual_changes(values):
    """Residual changes (Eq. 1): log changes less calendar-month and cross-cell terms."""
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 2 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError(
            "radiance must be a finite, non-negative nodes x months matrix"
        )
    x = np.diff(np.log1p(y), axis=1)
    for phase in range(12):
        idx = np.arange(phase, x.shape[1], 12)
        if idx.size:
            x[:, idx] -= x[:, idx].mean(axis=1, keepdims=True)
    x -= np.median(x, axis=0, keepdims=True)
    return x


def activation(residual):
    """Activation histories (Eq. 2) and the threshold, the s.d. of all residuals."""
    r = np.asarray(residual, dtype=np.float64)
    threshold = max(float(np.std(r, ddof=0)), 1e-9)
    return (r > threshold).astype(np.int8), threshold


def logmultiset(alphabet_size, sample_size):
    return float(
        gammaln(alphabet_size + sample_size)
        - gammaln(sample_size + 1)
        - gammaln(alphabet_size)
    )


def binary_rmi_matrix(symbols):
    """Reduced mutual information (Eq. 3) of every pair of histories, in nats."""
    x = np.asarray(symbols)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isin(x, (0, 1)).all():
        raise ValueError("expected binary nodes x changes matrix, dimensions >= 2")
    n, t = x.shape
    xf = x.astype(np.float64, copy=False)
    a = xf.sum(axis=1)
    k = xf @ xf.T
    constant = 2 * logmultiset(2, t) - logmultiset(4, t) + gammaln(t + 1)
    margins = gammaln(a + 1) + gammaln(t - a + 1)
    joint = (
        gammaln(k + 1)
        + gammaln(a[:, None] - k + 1)
        + gammaln(a[None, :] - k + 1)
        + gammaln(t - a[:, None] - a[None, :] + k + 1)
    )
    rmi = constant - margins[:, None] - margins[None, :] + joint
    rmi = 0.5 * (rmi + rmi.T)
    np.fill_diagonal(rmi, 0.0)
    return rmi


@dataclass(frozen=True)
class ReconstructionResult:
    edges: np.ndarray
    edge_scores: np.ndarray
    dl_curve: np.ndarray
    candidate_edge_count: int
    positive_rmi_count: int

    @property
    def selected_edge_count(self):
        return len(self.edges)


def select_mdl(scores):
    """Links of the minimum description length network (Eq. 4), possibly none."""
    upper = np.triu_indices(len(scores), 1)
    values = np.asarray(scores, dtype=np.float64)[upper]
    order = np.argsort(-values, kind="mergesort")
    ordered = values[order]
    omega = len(values)
    positive = int(np.count_nonzero(ordered > 0))
    limit = min(positive, int(np.floor(0.5 * omega)))
    e = np.arange(omega + 1, dtype=np.float64)
    cost = gammaln(omega + 1) - gammaln(e + 1) - gammaln(omega - e + 1)
    full = cost - np.r_[0.0, np.cumsum(ordered, dtype=np.float64)]
    curve = full[: limit + 1] - full[0]
    star = int(np.argmin(curve))
    return ReconstructionResult(
        np.column_stack(upper)[order][:star].astype(np.int64),
        ordered[:star],
        curve,
        omega,
        positive,
    )


def mdl_reconstruct(symbols):
    return select_mdl(binary_rmi_matrix(symbols))


def association_counts(symbols, edge_indices):
    """Joint activation counts of each link and the sign of its association."""
    s, t = np.asarray(edge_indices, dtype=int).reshape(-1, 2).T
    x, y = symbols[s].astype(np.int64), symbols[t].astype(np.int64)
    a, b = x.sum(1), y.sum(1)
    n11 = (x * y).sum(1)
    count = symbols.shape[1]
    return pd.DataFrame(
        dict(
            n11=n11,
            n10=a - n11,
            n01=b - n11,
            n00=count - a - b + n11,
            association_sign=np.sign(count * n11 - a * b).astype(np.int8),
        )
    )


def local_coordinates(cell_ids):
    ll = np.asarray([h3.cell_to_latlng(str(c)) for c in cell_ids])
    lat0, lon0 = ll.mean(axis=0)
    xy = np.column_stack(
        (
            (ll[:, 1] - lon0) * 111.320 * np.cos(np.radians(lat0)),
            (ll[:, 0] - lat0) * 110.574,
        )
    )
    return ll, xy


def gini(values):
    x = np.sort(np.asarray(values, float))
    if not len(x) or x.sum() <= 0:
        return 0.0
    return float(
        2 * np.sum(np.arange(1, len(x) + 1) * x) / (len(x) * x.sum())
        - (len(x) + 1) / len(x)
    )


def network_statistics(nodes, edges):
    """Network measures, with zero participation and reach for empty graphs."""
    graph = nx.Graph()
    ids = nodes.cell_id.astype(str).tolist()
    graph.add_nodes_from(ids)
    graph.add_edges_from(zip(edges.source.astype(str), edges.target.astype(str)))
    parts = sorted(
        (c for c in nx.connected_components(graph) if len(c) > 1),
        key=lambda c: (-len(c), min(c)),
    )
    sizes = np.array([len(c) for c in parts])
    active = int(sizes.sum())
    p = sizes / active if active else np.array([])
    effective = float(np.exp(-np.sum(p * np.log(p)))) if active else 0.0
    n, e = len(ids), len(edges)
    out = dict(
        n_nodes=n,
        n_edges=e,
        candidate_pair_count=n * (n - 1) // 2,
        edge_density=2 * e / (n * (n - 1)) if n > 1 else 0.0,
        participation=active / n if n else 0.0,
        reach=int(sizes[0]) / n if active else 0.0,
        component_count=len(parts),
        effective_groups=effective,
        degree_gini=gini([graph.degree(c) for c in ids]),
    )
    if {"x_km", "y_km"}.issubset(nodes):
        xy = nodes.set_index("cell_id")[["x_km", "y_km"]]
        distances = pdist(xy.to_numpy(float))
        out["median_pair_distance_km"] = float(np.median(distances))
        out["median_edge_distance_km"] = (
            float(
                np.median(
                    np.linalg.norm(
                        xy.loc[edges.source].to_numpy()
                        - xy.loc[edges.target].to_numpy(),
                        axis=1,
                    )
                )
            )
            if e
            else np.nan
        )
    return out


def reconstruct_city_window(rows, start, end):
    panel = build_city_radiance_panel(rows, start=start, end=end)
    residual = residual_changes(panel.radiance)
    symbols, threshold = activation(residual)
    result = mdl_reconstruct(symbols)
    ids = np.asarray(panel.cell_ids)
    ll, xy = local_coordinates(ids)
    nodes = pd.DataFrame(
        dict(
            cell_id=ids,
            h3_resolution=[h3.get_resolution(str(cell)) for cell in ids],
            latitude=ll[:, 0],
            longitude=ll[:, 1],
            x_km=xy[:, 0],
            y_km=xy[:, 1],
            mean_ntl=panel.radiance.mean(1),
            observed_coverage=panel.observed_coverage,
        )
    )
    edges = pd.DataFrame(
        dict(
            source_index=result.edges[:, 0],
            target_index=result.edges[:, 1],
            source=ids[result.edges[:, 0]],
            target=ids[result.edges[:, 1]],
            weight=result.edge_scores,
        )
    )
    edges = pd.concat([edges, association_counts(symbols, result.edges)], axis=1)
    edges["sample_monthly_changes"] = symbols.shape[1]
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    graph.add_edges_from(zip(edges.source, edges.target))
    nodes["degree"] = [graph.degree(c) for c in ids]
    nodes["strength_rmi_nats"] = [
        sum(edges.loc[edges.source.eq(c) | edges.target.eq(c), "weight"]) for c in ids
    ]
    component = {
        cell: label
        for label, cells in enumerate(nx.connected_components(graph))
        for cell in cells
    }
    nodes["component_id"] = [component[c] for c in ids]
    statistics = network_statistics(nodes, edges)
    if not len(edges):
        statistics["median_pair_distance_km"] = np.nan
    summary = dict(
        city_id=panel.city_id,
        window_start=start,
        window_end=end,
        activation_threshold=threshold,
        mean_observed_coverage=float(nodes.observed_coverage.mean()),
        isolate_share=float(nodes.degree.eq(0).mean()),
        edge_distance_ratio=statistics["median_edge_distance_km"]
        / statistics["median_pair_distance_km"],
        **statistics,
    )
    return panel, residual, symbols, result, nodes, edges, summary


def run_example(output=None):
    """Rebuild the eleven Nagpur networks from monthly radiance, including Fig. 1."""
    output = Path(output) if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(DATA / "example_city/monthly_radiance.parquet")
    summaries = []
    for window_index, (window, start, end) in enumerate(WINDOWS):
        panel, r, a, result, nodes, edges, summary = reconstruct_city_window(
            rows, start, end
        )
        summary["window_id"] = window
        nodes.insert(0, "network_id", f"{panel.city_id}__{window}")
        edges.insert(0, "network_id", f"{panel.city_id}__{window}")
        summaries.append(summary)
        if window.startswith("w10"):
            if output is not None:
                nodes.to_parquet(
                    output / "nodes.parquet", compression="zstd", index=False
                )
                edges.to_parquet(
                    output / "edges.parquet", compression="zstd", index=False
                )
                np.savez_compressed(
                    output / "construction.npz",
                    cell_ids=np.array(panel.cell_ids),
                    months=panel.months.to_numpy(dtype="datetime64[ns]"),
                    radiance=panel.radiance,
                    residual=r,
                    activation=a,
                    rmi=binary_rmi_matrix(a),
                    dl_curve=result.dl_curve,
                )
    rolling = pd.DataFrame(summaries)
    if output is not None:
        rolling.to_parquet(
            output / "rolling_metadata.parquet", compression="zstd", index=False
        )
    return rolling


NETWORK_COLUMNS = [
    "city_id", "window_id", "window_index", "window_start", "window_end", "n_nodes",
    "n_edges", "candidate_pair_count", "edge_density", "degree_gini", "isolate_share",
    "component_count", "median_edge_distance_km", "median_pair_distance_km",
    "edge_distance_ratio", "mean_observed_coverage", "status", "error_type",
    "error_message", "network_id", "activation_threshold", "participation", "reach",
    "effective_groups", "city_name", "longitude", "latitude", "gadm_gid_value",
    "gadm_gid_column", "study_area_km2", "country_name", "world_region",
    "country_iso3", "selected_resolution", "window_months", "monthly_change_count",
]
NODE_COLUMNS = [
    "network_id", "cell_id", "degree", "strength_rmi_nats", "mean_ntl", "x_km", "y_km",
    "component_id", "latitude", "longitude", "observed_coverage", "h3_resolution",
    "clipped_area_m2", "radiance_support_area_m2",
]


def construct_global(monthly_path, catalogue_path, output):
    """Build the networks of every city and window and write the three tables."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalogue = pd.read_parquet(catalogue_path)
    all_nodes, all_edges, metadata = [], [], []
    support = pd.read_parquet(
        DATA / "spatial/cells.parquet",
        columns=["city_id", "cell_id", "clipped_area_m2", "radiance_support_area_m2"],
    )
    for city in catalogue.itertuples(index=False):
        rows = read_city_monthly(monthly_path, city.city_id)
        for window_index, (window, start, end) in enumerate(WINDOWS):
            network_id = f"{city.city_id}__{window}"
            months = len(pd.period_range(start, end, freq="M"))
            record = dict(
                city_id=city.city_id,
                network_id=network_id,
                window_id=window,
                window_index=window_index,
                window_months=months,
                monthly_change_count=months - 1,
            )
            record.update(
                {
                    c: getattr(city, c)
                    for c in [
                        "city_name",
                        "country_iso3",
                        "country_name",
                        "world_region",
                        "gadm_gid_column",
                        "gadm_gid_value",
                        "selected_resolution",
                        "longitude",
                        "latitude",
                        "study_area_km2",
                    ]
                    if hasattr(city, c)
                }
            )
            try:
                panel, residual, symbols, selection, n, e, s = reconstruct_city_window(
                    rows, start, end
                )
                if city.city_id == "hdntl_21347" and window_index == 10:
                    np.savez_compressed(
                        output / "example_construction.npz",
                        cell_ids=np.asarray(panel.cell_ids),
                        months=panel.months.to_numpy(),
                        radiance=panel.radiance,
                        residual=residual,
                        activation=symbols,
                        dl_curve=selection.dl_curve,
                    )
                n.insert(0, "network_id", network_id)
                e.insert(0, "network_id", network_id)
                n = n.merge(
                    support[support.city_id.eq(city.city_id)].drop(columns="city_id"),
                    on="cell_id",
                    how="left",
                    validate="one_to_one",
                )
                all_nodes.append(n)
                all_edges.append(e)
                record.update(s, status="valid_nonempty" if len(e) else "valid_empty")
            except ValueError as exc:
                record.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            record.update(
                window_start=str(pd.Timestamp(start)), window_end=str(pd.Timestamp(end))
            )
            metadata.append(record)
    networks = pd.DataFrame(metadata).reindex(columns=NETWORK_COLUMNS)
    counts = ["n_nodes", "n_edges", "candidate_pair_count", "component_count"]
    networks[counts] = networks[counts].astype("Int64")
    for name, frame in [
        ("networks", networks),
        ("nodes", pd.concat(all_nodes, ignore_index=True)[NODE_COLUMNS]),
        ("edges", pd.concat(all_edges, ignore_index=True)),
    ]:
        frame.to_parquet(output / f"{name}.parquet", compression="zstd", index=False)


def _scaled_dataset(dataset: object) -> np.ndarray:
    values = np.asarray(dataset[:], dtype=np.float64)
    fill_value = dataset.attrs.get("_FillValue")
    if fill_value is not None:
        fill = float(np.asarray(fill_value).reshape(-1)[0])
        values[values == fill] = np.nan
    scale = float(np.asarray(dataset.attrs.get("scale_factor", 1.0)).reshape(-1)[0])
    offset = float(np.asarray(dataset.attrs.get("offset", 0.0)).reshape(-1)[0])
    return values * scale + offset


def aggregate_tile_overlaps(
    layers: Mapping[str, np.ndarray],
    tile_index: pd.DataFrame,
) -> dict[str, np.ndarray]:
    rows = tile_index["local_row"].to_numpy(dtype=np.int64)
    cols = tile_index["local_col"].to_numpy(dtype=np.int64)
    area = tile_index["overlap_area_m2"].to_numpy(dtype=np.float64)
    cell = tile_index["global_cell_index"].to_numpy(dtype=np.int64)
    radiance = np.asarray(layers["radiance"])[rows, cols].astype(np.float64)
    observations = np.asarray(layers["observations"])[rows, cols].astype(np.float64)
    quality = np.asarray(layers["quality"])[rows, cols].astype(np.float64)
    std = np.asarray(layers["std"])[rows, cols].astype(np.float64)

    observed_quality = np.isin(quality, [0.0, 1.0])
    valid = (
        observed_quality
        & np.isfinite(radiance)
        & (radiance >= 0)
        & np.isfinite(observations)
        & (observations > 0)
    )
    std_valid = valid & np.isfinite(std) & (std >= 0)
    unique_cells, inverse = np.unique(cell, return_inverse=True)
    length = len(unique_cells)

    def total(weights: np.ndarray) -> np.ndarray:
        return np.bincount(inverse, weights=weights, minlength=length).astype(
            np.float64
        )

    return {
        "cell": unique_cells.astype(np.int64),
        "valid_area": total(np.where(valid, area, 0.0)),
        "radiance_area_sum": total(np.where(valid, radiance * area, 0.0)),
        "observation_area_sum": total(np.where(valid, observations * area, 0.0)),
        "std_area_sum": total(np.where(std_valid, std * area, 0.0)),
        "std_valid_area": total(np.where(std_valid, area, 0.0)),
        "good_quality_area": total(
            np.where((quality == 0.0) & (observations > 0), area, 0.0)
        ),
        "poor_quality_area": total(
            np.where((quality == 1.0) & (observations > 0), area, 0.0)
        ),
        "gap_filled_area": total(np.where(quality == 2.0, area, 0.0)),
    }


# Aggregation of VNP46A3 radiance to H3 cells ----------------------------------


def read_snow_free_layers(path):
    """Read the snow-free layers of a VNP46A3 file, with fill and scale applied."""
    import h5py

    names = {
        "radiance": "AllAngle_Composite_Snow_Free",
        "observations": "AllAngle_Composite_Snow_Free_Num",
        "quality": "AllAngle_Composite_Snow_Free_Quality",
        "std": "AllAngle_Composite_Snow_Free_Std",
    }
    with h5py.File(path, "r") as f:
        datasets = {}
        f.visititems(
            lambda name, obj: (
                datasets.update({name.rsplit("/", 1)[-1]: name})
                if isinstance(obj, h5py.Dataset)
                else None
            )
        )
        return {key: _scaled_dataset(f[datasets[name]]) for key, name in names.items()}


def build_pixel_overlap_index(cells, *, tile_bounds, shape):
    """Overlap area of each VNP46A3 pixel of a tile with each clipped H3 cell."""
    from shapely.geometry import box
    from shapely.ops import transform
    from pyproj import Transformer

    project = Transformer.from_crs(4326, 6933, always_xy=True).transform
    west, south, east, north = tile_bounds
    height, width = shape
    dx, dy = (east - west) / width, (north - south) / height
    tile = box(west, south, east, north)
    rows = []
    for c in cells.itertuples(index=False):
        geometry = c.geometry.intersection(tile)
        if geometry.is_empty:
            continue
        x0, y0, x1, y1 = geometry.bounds
        r0, r1 = max(0, int(np.floor((north - y1) / dy))), min(
            height - 1, int(np.floor((north - y0) / dy))
        )
        c0, c1 = max(0, int(np.floor((x0 - west) / dx))), min(
            width - 1, int(np.floor((x1 - west) / dx))
        )
        equal_area = transform(project, geometry)
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                pixel = transform(
                    project,
                    box(
                        west + col * dx,
                        north - (row + 1) * dy,
                        west + (col + 1) * dx,
                        north - row * dy,
                    ),
                )
                area = equal_area.intersection(pixel).area
                if area > 0:
                    rows.append((int(c.global_cell_index), row, col, area))
    return pd.DataFrame(
        rows, columns=["global_cell_index", "local_row", "local_col", "overlap_area_m2"]
    )


def aggregate_month(tile_inputs, cells):
    """Area-weighted monthly radiance of each cell from the overlapping pixels.

    Pixels with quality flag 0 or 1 are used; flag 2 and fill values are not.
    """
    count = len(cells)
    fields = [
        "valid_area",
        "radiance_area_sum",
        "observation_area_sum",
        "std_area_sum",
        "std_valid_area",
        "good_quality_area",
        "poor_quality_area",
        "gap_filled_area",
    ]
    sums = {key: np.zeros(count, dtype=np.float64) for key in fields}
    for path, index in tile_inputs:
        values = aggregate_tile_overlaps(read_snow_free_layers(path), index)
        for key in fields:
            np.add.at(sums[key], values["cell"], values[key])
    ordered = cells.sort_values("global_cell_index")
    if not np.array_equal(ordered.global_cell_index, np.arange(count)):
        raise ValueError("global_cell_index must be contiguous and zero based")
    full_area = ordered.pixel_overlap_area_m2.to_numpy(float)
    valid_area = sums["valid_area"]
    valid = valid_area > 0
    output = ordered.drop(columns=["geometry"], errors="ignore").copy()
    for column, numerator, denominator in [
        ("ntl_raw", "radiance_area_sum", valid_area),
        ("observed_days", "observation_area_sum", valid_area),
        ("radiance_std", "std_area_sum", sums["std_valid_area"]),
    ]:
        values = np.full(count, np.nan, dtype=np.float32)
        good = denominator > 0
        values[good] = (sums[numerator][good] / denominator[good]).astype(np.float32)
        output[column] = values
    for column, field in [
        ("valid_pixel_area_share", "valid_area"),
        ("good_quality_area_share", "good_quality_area"),
        ("poor_quality_area_share", "poor_quality_area"),
        ("gap_filled_area_share", "gap_filled_area"),
    ]:
        output[column] = np.clip(
            np.divide(sums[field], full_area, out=np.zeros(count), where=full_area > 0),
            0,
            1,
        ).astype(np.float32)
    output["usable_fscte"] = (
        valid & output.observed_days.ge(1) & output.valid_pixel_area_share.gt(0)
    )
    return output


def resolution_quality(child, parent, *, total_intersecting_cells, months=168):
    """Coverage, heterogeneity and balance scores of one candidate resolution."""
    child = child.apply(pd.to_numeric, errors="coerce")
    child = child.loc[:, child.notna().any()]
    x = child.to_numpy(dtype=float)
    n = x.shape[1]
    usable = int(np.isfinite(x).sum())
    coverage = (
        usable / (total_intersecting_cells * months)
        if total_intersecting_cells
        else 0.0
    )
    parent_ids = [
        h3.cell_to_parent(str(c), h3.get_resolution(str(c)) - 1) for c in child
    ]
    y = parent.reindex(index=child.index, columns=parent_ids).to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(axis=0)
    denominator = np.maximum(count, 1)
    mean_x = np.where(valid, x, 0.0).sum(axis=0) / denominator
    mean_y = np.where(valid, y, 0.0).sum(axis=0) / denominator
    centered_x = np.where(valid, x - mean_x, 0.0)
    centered_y = np.where(valid, y - mean_y, 0.0)
    square_x = np.square(centered_x).sum(axis=0)
    square_y = np.square(centered_y).sum(axis=0)
    comparable = (count >= 2) & (square_x > count * 1e-24) & (square_y > count * 1e-24)
    correlation = np.divide(
        (centered_x * centered_y).sum(axis=0),
        np.sqrt(square_x * square_y),
        out=np.full(n, np.nan),
        where=comparable,
    )
    gains = (1 - np.clip(correlation[np.isfinite(correlation)], -1, 1)) / 2
    gain = float(gains.mean()) if len(gains) else 0.0
    ratio = usable / (n * (n - 1)) if n > 1 else 0.0
    balance = min(ratio, 1 / ratio) if ratio > 0 else 0.0
    return dict(
        supported_node_count=n,
        usable_cell_period_count=usable,
        data_coverage_score=coverage,
        heterogeneity_gain=gain,
        heterogeneity_valid_cell_count=len(gains),
        balance_score=balance,
        quality_score_product=coverage * gain * balance,
    )


def select_global_resolutions(observations=None, output=None):
    """Select the resolution of every study area from the candidate panels."""
    import h5py

    observations = Path(observations or DATA / "observations/resolution_candidates.h5")
    output = Path(output or RESULTS / "resolution_selection")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(observations, "r") as archive:
        months = pd.to_datetime(archive["months"].asstr()[:])
        city_axes = {r: archive[f"r{r}/city_id"].asstr()[:] for r in [5, 6, 7, 8]}
        cell_axes = {r: archive[f"r{r}/cell_id"].asstr()[:] for r in [5, 6, 7, 8]}
        for city_id in sorted(set(city_axes[6])):
            panels = {}
            for resolution in [5, 6, 7, 8]:
                positions = np.flatnonzero(city_axes[resolution] == city_id)
                if not len(positions):
                    panels[resolution] = pd.DataFrame(index=months)
                    continue
                start, stop = int(positions[0]), int(positions[-1]) + 1
                if stop - start != len(positions):
                    raise ValueError("candidate observations must be grouped by city")
                group = archive[f"r{resolution}"]
                values = group["monthly_radiance"][:, start:stop].astype(float)
                eligible = group["usable_fscte"][:, start:stop].astype(bool)
                panels[resolution] = pd.DataFrame(
                    np.where(eligible, values, np.nan),
                    index=months,
                    columns=cell_axes[resolution][start:stop],
                )
            for resolution in [6, 7, 8]:
                child = panels[resolution]
                rows.append(
                    dict(
                        city_id=city_id,
                        resolution=resolution,
                        h_cell_count=len(child.columns),
                        period_count=len(months),
                        **resolution_quality(
                            child,
                            panels[resolution - 1],
                            total_intersecting_cells=len(child.columns),
                            months=len(months),
                        ),
                    )
                )
    scores = pd.DataFrame(rows)
    selected = pd.DataFrame(
        [select_resolution(g) for _, g in scores.groupby("city_id")]
    )
    selected = selected.rename(columns={"resolution": "selected_resolution"})
    scores.to_parquet(
        output / "candidate_scores.parquet", compression="zstd", index=False
    )
    selected.to_parquet(
        output / "selected_resolutions.parquet", compression="zstd", index=False
    )
    return scores, selected


def select_resolution(candidate_scores):
    """Resolution (6, 7 or 8) maximising the product of the three scores."""
    eligible = candidate_scores.loc[candidate_scores.resolution.isin([6, 7, 8])]
    return eligible.sort_values(
        ["quality_score_product", "resolution"], ascending=[False, True], kind="stable"
    ).iloc[0]


def materialize_selected_observations(selected, output, observations=None):
    """Write the monthly radiance of every city at its selected resolution."""
    import h5py
    import pyarrow as pa

    observations = Path(observations or DATA / "observations/resolution_candidates.h5")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    writer = None
    count = 0
    try:
        with h5py.File(observations, "r") as archive:
            months = pd.to_datetime(archive["months"].asstr()[:]).to_numpy()
            axes = {
                r: (
                    archive[f"r{r}/city_id"].asstr()[:],
                    archive[f"r{r}/cell_id"].asstr()[:],
                )
                for r in [6, 7, 8]
            }
            for row in selected.sort_values("city_id").itertuples(index=False):
                resolution = int(row.selected_resolution)
                city_axis, cell_axis = axes[resolution]
                positions = np.flatnonzero(city_axis == row.city_id)
                start, stop = int(positions[0]), int(positions[-1]) + 1
                group = archive[f"r{resolution}"]
                radiance = group["monthly_radiance"][:, start:stop].astype(float)
                eligible = group["usable_fscte"][:, start:stop].astype(bool)
                supported = (eligible & np.isfinite(radiance)).any(axis=0)
                cells = cell_axis[start:stop][supported]
                frame = pd.DataFrame(
                    dict(
                        city_id=np.repeat(str(row.city_id), len(cells) * len(months)),
                        analysis_cell_id=np.repeat(cells, len(months)),
                        month=np.tile(months, len(cells)),
                        ntl_raw=radiance[:, supported].T.reshape(-1),
                        usable_fscte=eligible[:, supported].T.reshape(-1),
                    )
                )
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary, table.schema, compression="zstd", compression_level=9
                    )
                writer.write_table(table, row_group_size=len(frame))
                count += len(frame)
    finally:
        if writer is not None:
            writer.close()
    temporary.replace(output)
    return count


# Land cover, buildings and OpenStreetMap ---------------------------------------
GLCFCS_IMPERVIOUS_CLASS = 190
GLCFCS_FILL_CLASSES = (0, 250)


def bounds_intersect(
    left: np.ndarray,
    bottom: np.ndarray,
    right: np.ndarray,
    top: np.ndarray,
    other: tuple[float, float, float, float],
) -> np.ndarray:
    return (
        (left < other[2]) & (right > other[0]) & (bottom < other[3]) & (top > other[1])
    )


def _raster_grids_aligned(left: Any, right: Any) -> bool:
    """Whether two rasters share one grid, up to rounding in the metadata."""

    if (
        left.crs != right.crs
        or int(left.width) != int(right.width)
        or int(left.height) != int(right.height)
    ):
        return False
    left_transform = np.asarray(tuple(left.transform)[:6], dtype=float)
    right_transform = np.asarray(tuple(right.transform)[:6], dtype=float)
    return bool(
        np.allclose(
            left_transform,
            right_transform,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
    )


def _window_for_bounds(dataset: Any, bounds: tuple[float, float, float, float]):
    from rasterio.windows import Window

    inverse = ~dataset.transform
    col0, row0 = inverse * (bounds[0], bounds[3])
    col1, row1 = inverse * (bounds[2], bounds[1])
    first_col = max(0, int(floor(min(col0, col1))))
    last_col = min(dataset.width, int(ceil(max(col0, col1))))
    first_row = max(0, int(floor(min(row0, row1))))
    last_row = min(dataset.height, int(ceil(max(row0, row1))))
    if first_col >= last_col or first_row >= last_row:
        return None
    return Window(first_col, first_row, last_col - first_col, last_row - first_row)


def _occupied_chunk_windows(
    dataset: Any, geometry_bounds: np.ndarray, chunk_pixels: int
) -> Iterable[Any]:
    """Raster windows that overlap at least one geometry."""

    from rasterio.windows import Window

    chunk = int(chunk_pixels)
    keys: set[tuple[int, int]] = set()
    for values in np.asarray(geometry_bounds, dtype=float):
        window = _window_for_bounds(dataset, tuple(float(value) for value in values))
        if window is None:
            continue
        first_row = (int(window.row_off) // chunk) * chunk
        last_row = int(window.row_off + window.height - 1) // chunk * chunk
        first_col = (int(window.col_off) // chunk) * chunk
        last_col = int(window.col_off + window.width - 1) // chunk * chunk
        for row in range(first_row, last_row + 1, chunk):
            for col in range(first_col, last_col + 1, chunk):
                keys.add((row, col))
    for row, col in sorted(keys):
        yield Window(
            col,
            row,
            min(chunk, dataset.width - col),
            min(chunk, dataset.height - row),
        )


def _projected_pixel_area_rows(dataset: Any, window: Any) -> np.ndarray:
    """Area in square metres of the pixels of each row of a window."""

    from pyproj import Geod

    height = int(window.height)
    if dataset.crs is not None and dataset.crs.is_projected:
        area = abs(float(dataset.transform.a * dataset.transform.e))
        return np.full(height, area, dtype=float)
    geod = Geod(ellps="WGS84")
    transform = dataset.window_transform(window)
    areas = np.empty(height, dtype=float)
    for row in range(height):
        x0, y0 = transform * (0, row)
        x1, y1 = transform * (1, row + 1)
        area, _ = geod.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])
        areas[row] = abs(float(area))
    return areas


def _rasterized_labels(
    shapes: Sequence[tuple[Any, int]],
    *,
    dataset: Any,
    window: Any,
    subpixel_factor: int,
) -> np.ndarray:
    from affine import Affine
    from rasterio.features import rasterize

    factor = int(subpixel_factor)
    transform = dataset.window_transform(window) * Affine.scale(1.0 / factor)
    return rasterize(
        shapes,
        out_shape=(int(window.height) * factor, int(window.width) * factor),
        transform=transform,
        fill=0,
        all_touched=False,
        dtype="int32",
    )


def _accumulate_bincount(
    destination: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
) -> None:
    keep = valid & (labels > 0)
    if not np.any(keep):
        return
    destination += np.bincount(
        labels[keep], weights=weights[keep], minlength=len(destination)
    )[: len(destination)]


def aggregate_aligned_amount_rasters(
    cells: Any,
    datasets: Mapping[str, Any],
    *,
    chunk_pixels: int,
    subpixel_factor: int,
) -> pd.DataFrame:
    """Sum per-pixel amounts of aligned rasters over clipped H3 cells.

    Pixels on cell boundaries are split on a sub-pixel grid.
    """

    import geopandas as gpd
    from shapely.geometry import box

    if not isinstance(cells, gpd.GeoDataFrame):
        cells = gpd.GeoDataFrame(cells, geometry="geometry", crs="EPSG:4326")
    first = next(iter(datasets.values()))
    projected = cells.to_crs(first.crs).reset_index(drop=True)
    projected["_label"] = np.arange(1, len(projected) + 1, dtype=np.int32)
    exact_area = cells.to_crs("EPSG:6933").geometry.area.to_numpy(dtype=float)
    bounds = projected.geometry.bounds.to_numpy(dtype=float)
    arrays = {name: np.zeros(len(projected) + 1, dtype=float) for name in datasets}
    valid_areas = {name: np.zeros(len(projected) + 1, dtype=float) for name in datasets}
    support_area = np.zeros(len(projected) + 1, dtype=float)
    occupied = list(_occupied_chunk_windows(first, bounds, int(chunk_pixels)))
    if occupied:
        factor = int(subpixel_factor)
        fraction = 1.0 / float(factor * factor)
        for window in occupied:
            chunk_bounds = first.window_bounds(window)
            selected = bounds_intersect(
                bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3], chunk_bounds
            )
            if not np.any(selected):
                continue
            chunk_polygon = box(*chunk_bounds)
            shapes = [
                (geometry, int(label))
                for geometry, label in projected.loc[
                    selected, ["geometry", "_label"]
                ].itertuples(index=False, name=None)
                if geometry.intersects(chunk_polygon)
            ]
            if not shapes:
                continue
            labels_high = _rasterized_labels(
                shapes,
                dataset=first,
                window=window,
                subpixel_factor=factor,
            )
            row_area = _projected_pixel_area_rows(first, window)
            pixel_area = np.repeat(row_area[:, None], int(window.width), axis=1)
            reads = {
                name: dataset.read(1, window=window, masked=True)
                for name, dataset in datasets.items()
            }
            for offset_row in range(factor):
                for offset_col in range(factor):
                    labels = labels_high[offset_row::factor, offset_col::factor]
                    area_weights = pixel_area * fraction
                    _accumulate_bincount(
                        support_area,
                        labels,
                        area_weights,
                        np.ones(labels.shape, dtype=bool),
                    )
                    for name, values in reads.items():
                        numeric = np.asarray(values.data, dtype=float)
                        valid = ~np.ma.getmaskarray(values) & np.isfinite(numeric)
                        _accumulate_bincount(
                            arrays[name], labels, numeric * fraction, valid
                        )
                        _accumulate_bincount(
                            valid_areas[name], labels, area_weights, valid
                        )
    equal_area = cells.to_crs("EPSG:6933")
    centroids = equal_area.geometry.centroid
    result = pd.DataFrame(
        {
            "city_id": cells["city_id"].astype(str).to_numpy(),
            "cell_id": cells["cell_id"].astype(str).to_numpy(),
            "cell_area_m2": exact_area,
            "cell_centroid_x_m": centroids.x.to_numpy(dtype=float),
            "cell_centroid_y_m": centroids.y.to_numpy(dtype=float),
            "rasterized_support_area_m2": support_area[1:],
        }
    )
    for name in datasets:
        result[name] = arrays[name][1:]
        clipped_valid_area = np.minimum(valid_areas[name][1:], exact_area)
        result[f"{name}__valid_area_m2"] = clipped_valid_area
        result[f"{name}__valid_share"] = np.divide(
            clipped_valid_area,
            exact_area,
            out=np.full(len(result), np.nan),
            where=exact_area > 0.0,
        )
    return result


def aggregate_glcfcs_impervious_history(
    cells: Any,
    annual_dataset: Any,
    historical_dataset: Any,
    *,
    annual_year_to_band: Mapping[int, int],
    historical_year_to_band: Mapping[int, int],
    horizons: Sequence[Mapping[str, int]],
    impervious_class: int = GLCFCS_IMPERVIOUS_CLASS,
    fill_classes: Sequence[int] = GLCFCS_FILL_CLASSES,
    chunk_pixels: int,
    subpixel_factor: int = 1,
) -> pd.DataFrame:
    """Impervious area of each cell from GLC-FCS30D, 1985 to 2022."""

    import geopandas as gpd
    from shapely.geometry import box

    annual_map = {int(year): int(band) for year, band in annual_year_to_band.items()}
    historical_map = {
        int(year): int(band) for year, band in historical_year_to_band.items()
    }
    if not _raster_grids_aligned(annual_dataset, historical_dataset):
        raise ValueError("annual and historical GLC tile grids are not aligned")
    if not isinstance(cells, gpd.GeoDataFrame):
        cells = gpd.GeoDataFrame(cells, geometry="geometry", crs="EPSG:4326")
    projected = cells.to_crs(annual_dataset.crs).reset_index(drop=True)
    projected["_label"] = np.arange(1, len(projected) + 1, dtype=np.int32)
    exact = cells.to_crs("EPSG:6933")
    exact_area = exact.geometry.area.to_numpy(dtype=float)
    bounds = projected.geometry.bounds.to_numpy(dtype=float)

    year_sources: dict[int, tuple[Any, int]] = {
        year: (historical_dataset, band) for year, band in historical_map.items()
    }
    year_sources.update(
        {year: (annual_dataset, band) for year, band in annual_map.items()}
    )
    years = sorted(year_sources)
    normalized_horizons: list[tuple[int, int]] = []
    for spec in horizons:
        start = int(spec["baseline_year"])
        end = int(spec["endpoint_year"])
        if start not in year_sources or end not in year_sources or end <= start:
            raise ValueError(f"invalid GLC prospective horizon: {start}-{end}")
        normalized_horizons.append((start, end))

    names: list[str] = []
    for year in years:
        names.extend(
            [
                f"glcfcs_impervious_area_m2_{year}",
                f"glcfcs_valid_area_m2_{year}",
            ]
        )
    for start, end in normalized_horizons:
        names.extend(
            [
                f"glcfcs_new_impervious_area_m2_{start}_{end}",
                f"glcfcs_lost_impervious_area_m2_{start}_{end}",
                f"glcfcs_persistent_new_impervious_area_m2_{start}_{end}",
                f"glcfcs_valid_area_m2_{start}_{end}",
            ]
        )
    arrays = {name: np.zeros(len(projected) + 1, dtype=float) for name in names}
    occupied = list(_occupied_chunk_windows(annual_dataset, bounds, int(chunk_pixels)))
    factor = int(subpixel_factor)
    fraction = 1.0 / float(factor * factor)
    fills = np.asarray([int(value) for value in fill_classes], dtype=int)
    for window in occupied:
        chunk_bounds = annual_dataset.window_bounds(window)
        selected = bounds_intersect(
            bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3], chunk_bounds
        )
        if not np.any(selected):
            continue
        chunk_polygon = box(*chunk_bounds)
        shapes = [
            (geometry, int(label))
            for geometry, label in projected.loc[
                selected, ["geometry", "_label"]
            ].itertuples(index=False, name=None)
            if geometry.intersects(chunk_polygon)
        ]
        if not shapes:
            continue
        labels_high = _rasterized_labels(
            shapes,
            dataset=annual_dataset,
            window=window,
            subpixel_factor=factor,
        )
        states: dict[int, np.ndarray] = {}
        valid_states: dict[int, np.ndarray] = {}
        for year, (dataset, band) in year_sources.items():
            masked = dataset.read(int(band), window=window, masked=True)
            values = np.asarray(masked.data, dtype=int)
            valid = (
                ~np.ma.getmaskarray(masked) & ~np.isin(values, fills) & (values >= 0)
            )
            states[year] = values == int(impervious_class)
            valid_states[year] = valid
        row_area = _projected_pixel_area_rows(annual_dataset, window)
        pixel_area = np.repeat(row_area[:, None], int(window.width), axis=1)
        for offset_row in range(factor):
            for offset_col in range(factor):
                labels = labels_high[offset_row::factor, offset_col::factor]
                area = pixel_area * fraction
                for year in years:
                    valid = valid_states[year]
                    _accumulate_bincount(
                        arrays[f"glcfcs_impervious_area_m2_{year}"],
                        labels,
                        area,
                        valid & states[year],
                    )
                    _accumulate_bincount(
                        arrays[f"glcfcs_valid_area_m2_{year}"],
                        labels,
                        area,
                        valid,
                    )
                for start, end in normalized_horizons:
                    valid = valid_states[start] & valid_states[end]
                    _accumulate_bincount(
                        arrays[f"glcfcs_new_impervious_area_m2_{start}_{end}"],
                        labels,
                        area,
                        valid & ~states[start] & states[end],
                    )
                    _accumulate_bincount(
                        arrays[f"glcfcs_lost_impervious_area_m2_{start}_{end}"],
                        labels,
                        area,
                        valid & states[start] & ~states[end],
                    )
                    persistent_valid = valid.copy()
                    persistent_new = ~states[start] & states[end]
                    start_confirmation = start + 1
                    end_confirmation = end - 1
                    if start_confirmation < end_confirmation:
                        persistent_valid &= valid_states[start_confirmation]
                        persistent_new &= ~states[start_confirmation]
                    if end_confirmation > start:
                        persistent_valid &= valid_states[end_confirmation]
                        persistent_new &= states[end_confirmation]
                    _accumulate_bincount(
                        arrays[
                            f"glcfcs_persistent_new_impervious_area_m2_{start}_{end}"
                        ],
                        labels,
                        area,
                        persistent_valid & persistent_new,
                    )
                    _accumulate_bincount(
                        arrays[f"glcfcs_valid_area_m2_{start}_{end}"],
                        labels,
                        area,
                        persistent_valid,
                    )

    centroids = exact.geometry.centroid
    result_columns: dict[str, object] = {
        "city_id": cells["city_id"].astype(str).to_numpy(),
        "cell_id": cells["cell_id"].astype(str).to_numpy(),
        "cell_area_m2": exact_area,
        "cell_centroid_x_m": centroids.x.to_numpy(dtype=float),
        "cell_centroid_y_m": centroids.y.to_numpy(dtype=float),
    }
    for name in names:
        values = arrays[name][1:]
        if "valid_area_m2" in name:
            values = np.minimum(values, exact_area)
        result_columns[name] = values
    return pd.DataFrame(result_columns)


CATEGORY_RULES: tuple[tuple[str, tuple[tuple[str, set[str] | None], ...]], ...] = (
    (
        "transit",
        (
            ("railway", {"station", "halt", "tram_stop", "subway_entrance"}),
            ("public_transport", {"station", "stop_position", "stop_area", "platform"}),
            ("amenity", {"bus_station", "ferry_terminal", "taxi"}),
            ("aeroway", {"terminal", "aerodrome", "gate"}),
            ("highway", {"bus_stop"}),
        ),
    ),
    (
        "industrial",
        (
            ("landuse", {"industrial", "quarry", "depot"}),
            ("man_made", {"works", "chimney"}),
            ("building", {"industrial", "warehouse", "factory"}),
        ),
    ),
    (
        "commercial",
        (
            ("shop", None),  # any shop=*
            (
                "amenity",
                {
                    "restaurant",
                    "cafe",
                    "bank",
                    "marketplace",
                    "fast_food",
                    "pub",
                    "bar",
                    "cinema",
                    "theatre",
                    "fuel",
                    "pharmacy",
                    "atm",
                    "post_office",
                    "nightclub",
                    "casino",
                },
            ),
            ("landuse", {"commercial", "retail"}),
            ("office", None),
            ("tourism", {"hotel", "motel", "hostel"}),
        ),
    ),
    (
        "residential",
        (
            ("landuse", {"residential"}),
            (
                "building",
                {
                    "residential",
                    "apartments",
                    "house",
                    "detached",
                    "dormitory",
                    "terrace",
                },
            ),
        ),
    ),
)


def classify_osm_tags(tags: Mapping[str, str]) -> str | None:
    for category, rules in CATEGORY_RULES:
        for key, allowed in rules:
            value = tags.get(key)
            if value is None:
                continue
            if allowed is None or value in allowed:
                return category
    return None


def load_osm_cell_composition(
    *,
    city_nodes: pd.DataFrame,
    cache_dir: str | Path,
) -> pd.DataFrame:
    """OpenStreetMap amenity counts by function on the cells of each network."""

    records: list[pd.DataFrame] = []
    cache = Path(cache_dir)
    for city_id, nodes in city_nodes.groupby("city_id", sort=True):
        path = cache / f"{city_id}.parquet"
        if not path.exists() or nodes.empty:
            continue
        poi = pd.read_parquet(path)
        if not {"lat", "lon", "category"}.issubset(poi.columns):
            continue
        node_ids = set(nodes["cell_id"].astype(str))
        resolution = h3.get_resolution(next(iter(node_ids)))
        poi["cell_id"] = [
            h3.latlng_to_cell(float(lat), float(lon), int(resolution))
            for lat, lon in zip(poi["lat"], poi["lon"], strict=True)
        ]
        poi = poi.loc[poi["cell_id"].isin(node_ids)]
        if poi.empty:
            continue
        composition = poi.groupby(["cell_id", "category"]).size().unstack(fill_value=0)
        composition.columns = [f"poi__{str(value)}" for value in composition.columns]
        composition["poi_total"] = composition.sum(axis=1)
        composition = composition.reset_index()
        composition.insert(0, "city_id", str(city_id))
        records.append(composition)
    if not records:
        return pd.DataFrame(columns=["city_id", "cell_id", "poi_total"])
    return pd.concat(records, ignore_index=True).fillna(0.0)


def load_network(city_id, window=None, *, directory=None):
    """Read a city's node/edge records, optionally for one rolling window."""
    directory = Path(directory or DATA / "global_networks")
    if window is None:
        network_ids = [f"{city_id}__{name}" for name, _, _ in WINDOWS]
    else:
        name = WINDOWS[window][0] if isinstance(window, int) else str(window)
        network_ids = [f"{city_id}__{name}"]
    return tuple(
        pd.read_parquet(
            directory / f"{name}.parquet", filters=[("network_id", "in", network_ids)]
        )
        for name in ["nodes", "edges"]
    )


# Google Open Buildings ------------------------------------------------------
OB_NATIVE_PIXEL_AREA_M2 = 0.25
OB_EMPTY_WINDOW = "Requested COG window is empty"
OB_REMOTE_ATTEMPTS = 8


def _ob_safe_window(src: Any, bounds) -> Any:
    from rasterio.windows import Window, from_bounds

    window = from_bounds(*bounds, transform=src.transform)
    full = Window(0, 0, src.width, src.height)
    return window.intersection(full).round_offsets().round_lengths()


def _ob_retry_url(url: str, *, attempt: int, nonce: int) -> str:
    """URL with a new query string, so GDAL does not reuse a failed cached read."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    if not str(url).startswith(("http://", "https://")):
        return str(url)
    parts = urlsplit(str(url))
    query = parse_qsl(parts.query, keep_blank_values=True)
    query.append(("retry", f"{int(nonce)}-{int(attempt)}"))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


def _ob_read_window(
    url: str,
    bounds,
    *,
    analysis_scale_m: float,
    attempts: int = OB_REMOTE_ATTEMPTS,
) -> tuple[np.ma.MaskedArray, Any]:
    import math
    import time
    import rasterio
    from affine import Affine

    last_error: Exception | None = None
    retry_nonce = time.time_ns()
    for attempt in range(1, attempts + 1):
        open_url = _ob_retry_url(str(url), attempt=attempt, nonce=retry_nonce)
        try:
            with rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_MULTIRANGE="SERIAL",
                GDAL_HTTP_CONNECTTIMEOUT="20",
                GDAL_HTTP_TIMEOUT="60",
                GDAL_HTTP_MAX_RETRY="4",
                GDAL_HTTP_RETRY_DELAY="1",
                GDAL_HTTP_RETRY_CODES="429,500,502,503,504",
                VSI_CACHE="FALSE",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            ):
                with rasterio.open(open_url) as src:
                    window = _ob_safe_window(src, bounds)
                    if window.width <= 0 or window.height <= 0:
                        raise ValueError(OB_EMPTY_WINDOW)
                    native_x = abs(float(src.transform.a))
                    native_y = abs(float(src.transform.e))
                    out_width = max(
                        1,
                        int(
                            math.ceil(float(window.width) * native_x / analysis_scale_m)
                        ),
                    )
                    out_height = max(
                        1,
                        int(
                            math.ceil(
                                float(window.height) * native_y / analysis_scale_m
                            )
                        ),
                    )
                    data = src.read(
                        indexes=[1, 2, 3],
                        window=window,
                        out_shape=(3, out_height, out_width),
                        masked=True,
                        resampling=rasterio.enums.Resampling.average,
                    ).astype(float)
                    transform = src.window_transform(window) * Affine.scale(
                        float(window.width) / out_width,
                        float(window.height) / out_height,
                    )
                    return data, transform
        except Exception as error:
            if isinstance(error, ValueError) and str(error) == OB_EMPTY_WINDOW:
                raise
            last_error = error
            if attempt < attempts:
                delay = min(20.0, 1.5 * 2 ** (attempt - 1))
                print(
                    "[open-buildings] transient COG read failure, "
                    f"retry {attempt + 1}/{attempts} in {delay:.1f}s: {url}",
                    flush=True,
                )
                time.sleep(delay)
    assert last_error is not None
    raise RuntimeError(
        f"COG read failed after {attempts} fresh HTTP attempts: {url}"
    ) from last_error


def _ob_aggregate_city_year(
    cells: Any,
    tile_rows: pd.DataFrame,
    *,
    analysis_scale_m: float,
) -> pd.DataFrame:
    from shapely.geometry import box, mapping
    from rasterio.features import geometry_mask

    accumulators = {
        str(cell_id): {
            "building_fractional_count": 0.0,
            "building_presence_area_proxy_m2": 0.0,
            "building_volume_proxy_m3": 0.0,
            "valid_area_m2": 0.0,
            "source_tile_count": 0,
        }
        for cell_id in cells["cell_id"].astype(str)
    }
    spatial_index = cells.sindex
    ordered_tiles = tile_rows.drop_duplicates("https_url").sort_values("https_url")
    covered_geometry = None
    for tile_number, tile in enumerate(ordered_tiles.itertuples(index=False), start=1):
        tile_geometry = box(
            float(tile.tile_min_x),
            float(tile.tile_min_y),
            float(tile.tile_max_x),
            float(tile.tile_max_y),
        )
        owned_geometry = (
            tile_geometry
            if covered_geometry is None
            else tile_geometry.difference(covered_geometry)
        )
        covered_geometry = (
            tile_geometry
            if covered_geometry is None
            else covered_geometry.union(tile_geometry)
        )
        if owned_geometry.is_empty:
            continue
        candidate_indexes = spatial_index.query(owned_geometry, predicate="intersects")
        if len(candidate_indexes) == 0:
            continue
        candidates = cells.iloc[np.asarray(candidate_indexes, dtype=int)].copy()
        clipped = candidates.geometry.intersection(owned_geometry)
        clipped = clipped.loc[~clipped.is_empty]
        if clipped.empty:
            continue
        read_bounds = clipped.union_all().bounds
        try:
            data, transform = _ob_read_window(
                str(tile.https_url),
                read_bounds,
                analysis_scale_m=analysis_scale_m,
            )
        except ValueError as error:
            if str(error) != OB_EMPTY_WINDOW:
                raise
            print(
                f"[open-buildings] skipped empty manifest/raster overlap: "
                f"{tile.https_url}",
                flush=True,
            )
            continue
        fractional_count = data[0]
        height = data[1]
        presence = data[2]
        pixel_area = abs(float(transform.a * transform.e))
        shared_valid = ~(
            np.ma.getmaskarray(fractional_count)
            | np.ma.getmaskarray(height)
            | np.ma.getmaskarray(presence)
        )
        frac = np.clip(fractional_count.filled(0.0), 0.0, None)
        conf = np.clip(presence.filled(0.0), 0.0, 1.0)
        heights = np.clip(height.filled(0.0), 0.0, 100.0)
        for candidate_index, geometry in clipped.items():
            cell_id = str(cells.loc[candidate_index, "cell_id"])
            inside = geometry_mask(
                [mapping(geometry)],
                out_shape=presence.shape,
                transform=transform,
                invert=True,
                all_touched=False,
            )
            valid = inside & shared_valid
            if not valid.any():
                continue
            accumulator = accumulators[cell_id]
            accumulator["building_fractional_count"] += float(
                frac[valid].sum() * pixel_area / OB_NATIVE_PIXEL_AREA_M2
            )
            accumulator["building_presence_area_proxy_m2"] += float(
                conf[valid].sum() * pixel_area
            )
            accumulator["building_volume_proxy_m3"] += float(
                (conf[valid] * heights[valid]).sum() * pixel_area
            )
            accumulator["valid_area_m2"] += float(valid.sum() * pixel_area)
            accumulator["source_tile_count"] += 1
        if tile_number % 50 == 0:
            print(
                f"[open-buildings] read {tile_number}/{len(tile_rows)} tiles",
                flush=True,
            )
    rows = [{"cell_id": cell_id, **values} for cell_id, values in accumulators.items()]
    return pd.DataFrame(rows)


def _ob_city_levels(city_id, catalog, cells_path, cache_dir):
    import geopandas as gpd

    cells = gpd.read_parquet(cells_path, filters=[("city_id", "==", city_id)])
    crs = catalog.selected_crs.dropna().unique()
    if len(crs) != 1:
        raise ValueError(f"Open Buildings requires one CRS for {city_id}")
    cells = cells.to_crs(str(crs[0]))
    cells["cell_area_m2"] = cells.geometry.area
    records = []
    for year in range(2016, 2024):
        path = cache_dir / f"{city_id}__{year}.parquet"
        if path.exists():
            part = pd.read_parquet(path)
        else:
            raw = _ob_aggregate_city_year(
                cells, catalog[catalog.year.eq(year)], analysis_scale_m=32.0
            )
            part = cells[["city_id", "cell_id", "cell_area_m2"]].merge(
                raw, on="cell_id", validate="one_to_one"
            )
            valid_area = part.valid_area_m2.replace(0, np.nan)
            part["year"] = year
            coverage_factor = part.cell_area_m2 / valid_area
            part["outcome_level"] = part.building_fractional_count * coverage_factor
            part["valid_share"] = (part.valid_area_m2 / part.cell_area_m2).clip(
                upper=1.0
            )
            part = part[["city_id", "cell_id", "year", "outcome_level", "valid_share"]]
            temporary = path.with_suffix(".parquet.part")
            part.to_parquet(temporary, compression="zstd", index=False)
            temporary.replace(path)
        records.append(part)
    return pd.concat(records, ignore_index=True)


def rebuild_open_buildings(output, *, jobs=3, catalog_path=None, cells_path=None):
    """Building counts of each cell, 2016 to 2023, from Open Buildings.

    Finished cities and years are saved, so a download can resume.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    output = Path(output)
    cache = output / "city_year_cache"
    cache.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(
        catalog_path or DATA / "inputs/open_buildings_tiles.parquet"
    )
    cells_path = Path(cells_path or DATA / "spatial/cells.parquet")
    complete = catalog.groupby("city_id").year.nunique()
    ids = sorted(complete.index[complete.eq(8)])
    records = []
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as executor:
        tasks = {
            executor.submit(
                _ob_city_levels,
                cid,
                catalog[catalog.city_id.eq(cid)],
                cells_path,
                cache,
            ): cid
            for cid in ids
        }
        for task in as_completed(tasks):
            records.append(task.result())
            print(f"Open Buildings: {len(records)}/{len(ids)} cities", flush=True)
    levels = pd.concat(records, ignore_index=True).sort_values(
        ["city_id", "cell_id", "year"]
    )
    path = output / "open_buildings_levels.parquet"
    levels.to_parquet(path, compression="zstd", index=False)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--example",
        action="store_true",
        help="rebuild the eleven Nagpur networks from monthly radiance",
    )
    p.add_argument(
        "--select-resolution",
        action="store_true",
        help="score the candidate H3 resolutions and select one for every city",
    )
    p.add_argument(
        "--open-buildings",
        action="store_true",
        help="rebuild the annual Open Buildings counts from public COGs",
    )
    p.add_argument(
        "--jobs", type=int, default=3, help="parallel downloads for --open-buildings"
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="build the networks of every city and window from monthly radiance",
    )
    p.add_argument(
        "--monthly",
        type=Path,
        default=DATA / "observations/monthly_radiance.parquet",
        help="monthly radiance table read by --all",
    )
    p.add_argument(
        "--catalogue",
        type=Path,
        default=DATA / "spatial/study_areas.parquet",
        help="study areas with their selected resolutions",
    )
    p.add_argument("--output", type=Path, help="output directory")
    args = p.parse_args()
    if args.select_resolution:
        destination = args.output or RESULTS / "resolution_selection"
        scores, selected = select_global_resolutions(output=destination)
        count = materialize_selected_observations(
            selected, Path(destination) / "monthly_radiance.parquet"
        )
        print(
            f"{len(scores)} candidate scores, {len(selected)} selected resolutions and {count:,} monthly records."
        )
    if args.open_buildings:
        print(
            rebuild_open_buildings(
                args.output or RESULTS / "open_buildings", jobs=args.jobs
            )
        )
    if args.example:
        result = run_example(args.output)
        print(
            result[["window_id", "n_nodes", "n_edges", "reach"]].to_string(index=False)
        )
    if args.all:
        construct_global(
            args.monthly, args.catalogue, args.output or RESULTS / "recomputed_networks"
        )
    if not (
        args.example
        or args.all
        or args.open_buildings
        or args.select_resolution
    ):
        p.print_help()


if __name__ == "__main__":
    main()
