# Code for: district university education and medication-treated diabetes classifications among national health screening examinees in South Korea, 2011–2024

This repository contains the analysis code for a district-level (229 districts × 14 years, 2011–2024) Bayesian spatio-temporal study of the share of national health screening examinees classified as treated for diabetes, and its association with district university education and other area characteristics. Models are fitted with R-INLA (negative binomial, BYM2 spatial effect, RW1 time effect, year iid effect) through a small fitting kit that freezes the model list, input signatures and robustness denominators before any model is fitted.

## What is included

- `code/`: scripts that build the outcome and expected counts (E), join covariates, check collinearity, define the model list, build alternative spatial graphs, prepare kit inputs, judge robustness, and produce the reported numbers and figures.
- `kit/`: the common fitting kit (input checks, signatures, one-model-per-process runner, output checks, summary) and the 593-link district graph it hashes.
- `config/`: the frozen model list (`models.csv`, identical to the `models_kit.csv` used for fitting), the kit configuration (`config.json`), district adjacency graphs (`graph_*.graph`, INLA format) and the district order table (`area_map_229.csv`). These are public administrative geography and contain no health data.

## What is not included

No data are redistributed: no source tables, panels, covariates, expected counts, model results, logs or manuscript text. The analysis therefore cannot be reproduced from this repository alone. It needs the public KOSIS tables of the National Health Insurance Service screening statistics (DT_35007_N098, N099, N105, N106), the corrected district covariate panel and its cell-status file, the district sex-by-age population table and the district boundary shapefile, which are not redistributed here.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `DMT_ROOT` | 01–06, 10, 05_graphs.R | Project folder. Scripts read and write `02_데이터/`, `03_검증/`, `04_사양/`, `입력/` and `config.json` inside it. |
| `NHIS_RAW` | 01, 04 | Folder with the KOSIS screening tables downloaded as CSV (`DT_35007_N098.csv`, ...). |
| `KOSIS_RAW` | 01, 02 | Folder with the same tables from the KOSIS API as JSON, one file per year (`<table>/<year>.json`). |
| `SCREENING_CODE_MAP` | 01 | CSV mapping KOSIS district codes (`C1`, name `n`) to the 229 analysis districts (`t`, `role`). |
| `DISTRICT_CODES` | 01 | CSV of the 229 analysis districts (`sigungu_cd`, `key`). |
| `EARLIER_E` | 01 | An earlier expected-count file, used only for a column-by-column comparison. |
| `COVARIATES` | 02 | Corrected district covariate panel (229 × 14 rows). |
| `COVARIATE_FLAGS` | 02, 10 | Cell-status file of the covariate panel (observed, interpolated, carried forward, ...). |
| `SEXAGE_POP` | 02 | District population by sex and 5-year age group. |
| `SHAPEFILE` | 05_graphs.R, 11 | District boundary shapefile (229 polygons, `region` column matching `area_map_229.csv`). |

Do not define any environment variable whose name starts with `KIT_`: the kit stops if one exists. The kit finds its own folder from the script location.

## Folder layout expected at run time

```
$DMT_ROOT/
  01_스크립트/   <- copy of code/ (08_test_judge.py reads ../입력/models_kit.csv; 11 and 12 write ../그림/)
  입력/          <- area_map_229.csv and graph_593.graph from config/; the other inputs are written by 05 and 06
  02_데이터/  03_검증/  04_사양/  그림/   <- create empty
```

`05_graphs.R` and `06_kit_inputs.py` refuse to overwrite their outputs, so the copies of `graph_g577/knn*.graph`, `models.csv` and `config.json` in `config/` are for reference; a full run regenerates them. In `config.json`, `ho` is any folder name that appears in the path of `$DMT_ROOT`; the runner uses it only to detect another R process of the same project.

## Order of execution

1. `python3 01_outcome_E.py`: cross-checks CSV and JSON source tables, maps districts, computes counts, denominators and sex-standardised E.
2. `python3 02_panel_vif.py`: approximate sex-by-age E (primary E), covariate join, missing/filled-cell audit, VIF.
3. `python3 03_models.py`: fixed model list and expected rows per model.
4. `python3 04_bucheon.py` (optional): checks city-row vs district-row use for one city.
5. `Rscript 05_graphs.R`: 577-link and 3/4/5-nearest-neighbour graphs from the shapefile.
6. `python3 06_kit_inputs.py`: kit panel, `models_kit.csv` and `config.json`.
7. Kit (`K=<repo>/kit`, `R=$DMT_ROOT`, create an empty `$R/목록/`):
   `python3 -I $K/kit_prepare.py $R` → add `first <pre-fit list SHA-256>` to `$R/목록/허용.txt` → `python3 -I $K/kit_drive.py $R first` → `python3 -I $K/kit_check.py $R shape` and `freeze <n>` → add `all <pre-fit SHA-256> <출력구조_고정.json SHA-256>` → `python3 -I $K/kit_drive.py $R all` → `python3 -I $K/kit_check.py $R complete` → add `summary <완료.json SHA-256>` → `python3 -I $K/kit_summary.py $R`.
8. `python3 -I 07_judge.py $R` (robustness grades); `python3 08_test_judge.py` tests the judging rules with synthetic values.
9. `python3 10_facts.py`, `python3 11_figures.py`, `python3 12_figure_education.py`: reported numbers and figures. `10_facts.py` first verifies `$DMT_ROOT/00_SHA256_적합전.txt` and a hash list of result files `$DMT_ROOT/00_SHA256_결과.txt` (`sha256  path` per line).

Korean strings in the code are functional values (folder and file names, column names, model roles and batch labels, district names, console messages parsed by the kit) and are kept as they are.

## Software

Analysis environment: Python 3.9.6 (pandas 2.3.3, numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.4, geopandas 1.0.1); R 4.6.0 with INLA 25.10.19, sf 1.1.1, spdep 1.4.2, stringi, Matrix, jsonlite and digest. The kit sets `num.threads="1:1"` and keeps INLA `safe=TRUE`.

## License

MIT (see `LICENSE`).
