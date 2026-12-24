# ModelForge raw datasets

## Auto MPG regression benchmark

The [UCI Auto MPG dataset (ID 9)](https://archive.ics.uci.edu/dataset/9/auto-mpg) is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite: Quinlan, R. (1993), *Auto MPG* [Dataset], UCI Machine Learning Repository, https://doi.org/10.24432/C5859H. Retrieved 2026-12-24 using `ucimlrepo`. `scripts/run_regression_benchmark.py` combines UCI's feature and target partitions, renames the target to `target`, and saves an ignored raw CSV. UCI's separate identifier partition is not included; missing feature values remain missing. The generated CSV SHA-256 is `8b37e7f59ab236c953dbd750ad6d0e24ef6e67ba4938bb8274824cc1caf0927d`. The benchmark creates a new unique run and holdout each time; preserve the existing run record for reproducibility.

The CSVs in `data/raw/` are source datasets for later development work. They are ignored by Git and are recreated with `python scripts/download_datasets.py`.

## Retrieval and provenance

### ADULT

- Official UCI source: https://archive.ics.uci.edu/dataset/2/adult
- Citation: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository.
- DOI: https://doi.org/10.24432/C5XW20
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Retrieved: 2026-12-23
- CSV: `data/raw/adult.csv`
- SHA-256: `1fb18938da56331e6d4a7adbb7e92d3ddd9b8db08dbcd17c0fe787930c475e04`
- Shape: 48842 rows x 15 columns
- Dtypes: `{"age": "int64", "capital-gain": "int64", "capital-loss": "int64", "education": "object", "education-num": "int64", "fnlwgt": "int64", "hours-per-week": "int64", "marital-status": "object", "native-country": "object", "occupation": "object", "race": "object", "relationship": "object", "sex": "object", "target": "string", "workclass": "object"}`
- Class distribution: `{"<=50K": 37155, ">50K": 11687}`
- Missing values: `{"age": 0, "capital-gain": 0, "capital-loss": 0, "education": 0, "education-num": 0, "fnlwgt": 0, "hours-per-week": 0, "marital-status": 0, "native-country": 857, "occupation": 2809, "race": 0, "relationship": 0, "sex": 0, "target": 0, "workclass": 2799}`

### WDBC

- Official UCI source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Citation: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository.
- DOI: https://doi.org/10.24432/C5DW2B
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Retrieved: 2026-12-23
- CSV: `data/raw/wdbc.csv`
- SHA-256: `f0c6e9cfd6530335cdc3fc48c3352a9a4b98dbb279c968e9955620d5c18ab71a`
- Shape: 569 rows x 31 columns
- Dtypes: `{"area1": "float64", "area2": "float64", "area3": "float64", "compactness1": "float64", "compactness2": "float64", "compactness3": "float64", "concave_points1": "float64", "concave_points2": "float64", "concave_points3": "float64", "concavity1": "float64", "concavity2": "float64", "concavity3": "float64", "fractal_dimension1": "float64", "fractal_dimension2": "float64", "fractal_dimension3": "float64", "perimeter1": "float64", "perimeter2": "float64", "perimeter3": "float64", "radius1": "float64", "radius2": "float64", "radius3": "float64", "smoothness1": "float64", "smoothness2": "float64", "smoothness3": "float64", "symmetry1": "float64", "symmetry2": "float64", "symmetry3": "float64", "target": "string", "texture1": "float64", "texture2": "float64", "texture3": "float64"}`
- Class distribution: `{"B": 357, "M": 212}`
- Missing values: `{"area1": 0, "area2": 0, "area3": 0, "compactness1": 0, "compactness2": 0, "compactness3": 0, "concave_points1": 0, "concave_points2": 0, "concave_points3": 0, "concavity1": 0, "concavity2": 0, "concavity3": 0, "fractal_dimension1": 0, "fractal_dimension2": 0, "fractal_dimension3": 0, "perimeter1": 0, "perimeter2": 0, "perimeter3": 0, "radius1": 0, "radius2": 0, "radius3": 0, "smoothness1": 0, "smoothness2": 0, "smoothness3": 0, "symmetry1": 0, "symmetry2": 0, "symmetry3": 0, "target": 0, "texture1": 0, "texture2": 0, "texture3": 0}`

## Transformations applied during retrieval

- Combined UCI-provided feature and target partitions, renaming the target to `target`.
- Stripped target-label whitespace and trailing periods.
- Converted literal question-mark missing-value sentinels to null values; no imputation was performed.
- Verified Adult targets are `<=50K` and `>50K` and WDBC targets are `B` and `M`.
- Verified WDBC metadata declares `ID` as an identifier and excluded it from the saved CSV.
- No imputation, encoding, scaling, train/test splitting, exploratory analysis, or model training was performed.

## Adult demo cleaning policy

This is an explicit, reproducible policy for `data/raw/adult.csv` only. It is not applied to user uploads, which remain strictly rejected when identical feature rows have conflicting target labels.

## Policy

1. Preserve the raw Adult CSV unchanged.
2. Remove exact full-row duplicates, retaining the first occurrence.
3. Identify equal feature vectors after duplicate removal.
4. Exclude every row in any feature group that has more than one target label.
5. Do not modify target labels, impute, encode, scale, or train.

## Actual Adult demo result

- Raw CSV: `data/raw/adult.csv`
- Processed CSV: `data/processed/adult_demo_clean.csv`
- Raw SHA-256: `1fb18938da56331e6d4a7adbb7e92d3ddd9b8db08dbcd17c0fe787930c475e04`
- Processed SHA-256: `16bfe613109ecadc8b3536d27ca7a7d98bea2d2db1e4be172b9830679da70fe0`
- Raw rows / class distribution: 48842 / `{"<=50K": 37155, ">50K": 11687}`
- Exact duplicate rows excluded: 52
- Contradictory feature groups excluded: 5 groups, 10 rows, affected classes `{"<=50K": 5, ">50K": 5}`
- Cleaned rows / class distribution: 48780 / `{"<=50K": 37104, ">50K": 11676}`
- Development / holdout rows: 39024 / 9756
- Development classes: `{"<=50K": 29683, ">50K": 9341}`
- Holdout classes: `{"<=50K": 7421, ">50K": 2335}`
- Split hash: `13697ec5abaafc4048b05975cb15eb28a4c3d7a31d53dd4f12ffe04dd57d689e`

## Limitations

The processed artifact intentionally drops contradictory examples, so it is suitable only as a documented Adult demo input. This policy can change class prevalence and does not resolve label quality for arbitrary uploads; those uploads continue to fail with a clear validation error.
