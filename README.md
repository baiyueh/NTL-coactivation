# Nighttime light coactivation networks

Code and data for B. He and A. Kirkley, *Nighttime light coactivation networks map coordinated urban growth worldwide*, [arXiv:2612.03318](https://arxiv.org/abs/2612.03318) (2026).

We build coactivation networks from monthly NASA Black Marble nighttime radiance for 650 cities worldwide. In each city, two cells of an H3 grid are linked when their months of anomalous brightening share enough information to justify the link under the minimum description length principle. Networks are built for eleven overlapping four-year windows from 2012 to 2025. This repository contains the networks, the code that builds and analyses them, and the inputs needed to reproduce the figures, tables and numbers reported in the paper.

## Contents

- `pipeline.py` selects the grid resolution of each city and builds the networks.
- `analysis.py` carries out the analyses reported in the paper.
- `figures.py` draws the figures.
- `reproduce_figures.ipynb` walks through the figures and tables.
- `data/` holds the observations, the networks and the inputs of the analyses.
- `results/` holds the outputs of the analyses.

## Getting started

```sh
conda env create -f environment.yml
conda activate city-coactivation
```

## Reproducing the paper

```sh
python pipeline.py --example
python analysis.py --prepared
jupyter nbconvert --to notebook --execute --inplace reproduce_figures.ipynb
```

The first command rebuilds the Nagpur networks shown in Fig. 1 from monthly radiance. The second recomputes the reported estimates (`results/estimates.csv`) and tables (`results/table_coherence.csv` is Table S1). The notebook draws the figures into `figures/`. The same figures can be drawn with `python figures.py --all`.

The degree distributions and link recurrence in `results/common_form/` and `results/persistence/` are recomputed from the released networks with `python analysis.py --form`.

## Data

- `data/global_networks/`: the coactivation networks, 7,078 networks in 650 cities, 450 of them empty. Three tables of networks, cells and links are joined by `network_id`, and each link carries its RMI score in nats.
- `data/observations/`: monthly radiance of each H3 cell from 2012 to 2025, and the candidate grids at H3 resolutions 5 to 8. These two files are archived on [Zenodo](https://doi.org/10.5281/zenodo.24735570) and are needed only for the full reproduction.
- `data/spatial/`: the study areas and their H3 cells.
- `data/example_city/`: the Nagpur example of Fig. 1.
- `data/inputs/`: OpenStreetMap amenities and the annual built area, building counts and impervious surface used in the external comparisons.
- `data/prepared/`: city-level results of the analyses, and the random seeds of the matching and bootstrap intervals.

## Full reproduction

The networks and analyses can be rebuilt from the monthly observations. Download them from Zenodo first:

```sh
curl -L --create-dirs -o data/observations/monthly_radiance.parquet "https://zenodo.org/records/24735570/files/monthly_radiance.parquet?download=1"
curl -L --create-dirs -o data/observations/resolution_candidates.h5 "https://zenodo.org/records/24735570/files/resolution_candidates.h5?download=1"
```

Then run:

```sh
python pipeline.py --select-resolution --output results/resolution_selection
python pipeline.py --all --monthly results/resolution_selection/monthly_radiance.parquet --output results/recomputed_networks
python analysis.py --all --networks results/recomputed_networks --monthly results/resolution_selection/monthly_radiance.parquet --output results/full_analyses
python analysis.py --sensitivities --networks results/recomputed_networks --monthly results/resolution_selection/monthly_radiance.parquet --output results/network_sensitivities
python analysis.py --distance-profiles --inputs results/full_analyses --output results/distance_profiles
python analysis.py --form --networks results/recomputed_networks --output results/recomputed_form
python analysis.py --figure-inputs --inputs results/full_analyses --sensitivity-results results/network_sensitivities --profile-results results/distance_profiles --networks results/recomputed_networks --output results/figure_inputs
python analysis.py --prepared results/figure_inputs --networks results/recomputed_networks --results results/recomputed_form --output results/recomputed_summaries
python figures.py --all --prepared results/figure_inputs --networks results/recomputed_networks --results results/recomputed_form --output results/recomputed_figures
```

Each script lists its options with `--help`. `pipeline.py` also contains the code that aggregates the satellite, land cover, building and OpenStreetMap data to H3 cells, which requires the original source data listed below.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The coactivation networks and the other data derived in this study are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the terms of the data sources below.

If you use the code or the networks, please cite:

```bibtex
@article{he2026coactivation,
  author  = {He, Baiyue and Kirkley, Alec},
  title   = {Nighttime light coactivation networks map coordinated urban growth worldwide},
  journal = {arXiv preprint arXiv:2612.03318},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.03318}
}
```

## Data sources

- NASA Black Marble VNP46A3 Collection 2: [dataset](https://doi.org/10.5067/VIIRS/VNP46A3.002) and [data use policy](https://www.earthdata.nasa.gov/engage/open-data-services-software/data-use-policy).
- GADM version 4.1: administrative boundaries for academic and non-commercial use under its [licence](https://gadm.org/license.html).
- © OpenStreetMap contributors: snapshot of May to July 2026 under the [ODbL](https://www.openstreetmap.org/copyright).
- Impact Observatory, Esri and Microsoft annual land cover: CC BY 4.0 under the [provider terms](https://docs.impactobservatory.com/legal.html).
- Google Open Buildings 2.5D Temporal: [dataset and terms](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings-temporal_v1).
- GLC-FCS30D: [Zenodo version 2](https://zenodo.org/records/15063683) and [product paper](https://doi.org/10.5194/essd-16-1353-2024), CC BY 4.0.
- Natural Earth 1:110m land polygons, used in Fig. S1: [public domain](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/).
