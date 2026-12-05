"""Download and validate the two UCI datasets used in the CP610 project."""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
WINE_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
BREAST_CANCER_URL = (
    "https://archive.ics.uci.edu/static/public/17/"
    "breast+cancer+wisconsin+diagnostic.zip"
)
BREAST_FEATURES = [
    f"{name}{suffix}"
    for suffix in (1, 2, 3)
    for name in (
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry",
        "fractal_dimension",
    )
]


def _download_archive(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "CP610-Outlier-Detection/1.0"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def _archive_member(archive_bytes: bytes, filename: str) -> bytes:
    with ZipFile(BytesIO(archive_bytes)) as archive:
        member = next(
            (name for name in archive.namelist() if Path(name).name.lower() == filename.lower()),
            None,
        )
        if member is None:
            raise ValueError(f"UCI archive does not contain {filename}.")
        return archive.read(member)


def _validate_wine(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) != 1599:
        raise ValueError(
            f"Expected 1,599 red-wine observations, found {len(df)}; refusing to use an "
            "unverified or mixed-color dataset."
        )
    if "quality" not in {str(column).strip().lower() for column in df.columns}:
        raise ValueError("Wine Quality source is missing the quality target column.")
    color_columns = [
        column for column in df.columns
        if str(column).strip().lower() in {"color", "type"}
    ]
    if color_columns:
        colors = df[color_columns[0]].astype(str).str.strip().str.lower().unique()
        if len(colors) != 1 or colors[0] != "red":
            raise ValueError(f"Wine source is not confirmed red-only: {colors.tolist()}")
    return df


def _parse_wine(csv_bytes: bytes) -> pd.DataFrame:
    return _validate_wine(pd.read_csv(BytesIO(csv_bytes), sep=";"))


def _parse_breast_cancer(data_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(
        BytesIO(data_bytes),
        header=None,
        names=["id", "diagnosis", *BREAST_FEATURES],
    )
    if len(df) != 569:
        raise ValueError(f"Expected 569 diagnostic observations, found {len(df)}.")
    if not df["diagnosis"].isin(["M", "B"]).all():
        raise ValueError("Unexpected diagnosis values in the diagnostic source.")
    return df


def download_wine() -> pd.DataFrame:
    """Save the unchanged official red-wine CSV and return its parsed contents."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / "winequality-red.csv"
    if path.exists():
        return _validate_wine(pd.read_csv(path, sep=";"))
    csv_bytes = _archive_member(_download_archive(WINE_URL), "winequality-red.csv")
    df = _parse_wine(csv_bytes)
    path.write_bytes(csv_bytes)
    return df


def download_breast_cancer() -> pd.DataFrame:
    """Save the unchanged UCI data file and a named-column analysis CSV."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data_path = RAW_DIR / "wdbc.data"
    csv_path = RAW_DIR / "breast_cancer_wisconsin.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if len(df) != 569 or not {"id", "diagnosis", *BREAST_FEATURES}.issubset(df.columns):
            raise ValueError(f"Unexpected schema in {csv_path}.")
        return df
    if data_path.exists():
        data_bytes = data_path.read_bytes()
    else:
        data_bytes = _archive_member(_download_archive(BREAST_CANCER_URL), "wdbc.data")
        data_path.write_bytes(data_bytes)
    df = _parse_breast_cancer(data_bytes)
    df.to_csv(csv_path, index=False)
    return df


def _numeric_features(df: pd.DataFrame, dataset_name: str, excluded: set[str]) -> pd.DataFrame:
    drop_columns = [column for column in df.columns if str(column).strip().lower() in excluded]
    features = df.drop(columns=drop_columns).copy()
    features = features.apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any() or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset_name} contains missing or non-finite detector features.")
    return features


def load_local_datasets():
    """Return validated detector features and untouched source metadata separately."""
    wine_path = RAW_DIR / "winequality-red.csv"
    breast_path = RAW_DIR / "breast_cancer_wisconsin.csv"
    if not wine_path.exists() or not breast_path.exists():
        raise FileNotFoundError("Run `python -m src.data_loader` to download both datasets.")
    wine = _validate_wine(pd.read_csv(wine_path, sep=";"))
    breast = pd.read_csv(breast_path)
    if len(breast) != 569 or not {"id", "diagnosis", *BREAST_FEATURES}.issubset(breast.columns):
        raise ValueError(f"Unexpected schema or dimensions in {breast_path}.")
    if not breast["diagnosis"].isin(["M", "B"]).all():
        raise ValueError("Unexpected diagnosis values in the diagnostic source.")

    wine_features = _numeric_features(wine, "Wine Quality (Red)", {"quality", "color", "type"})
    breast_features = _numeric_features(
        breast, "Breast Cancer Wisconsin (Diagnostic)", {"id", "sample_code_number", "diagnosis"}
    )
    if wine_features.shape != (1599, 11):
        raise ValueError(f"Expected 1,599 x 11 wine detector matrix, found {wine_features.shape}.")
    if breast_features.shape != (569, 30):
        raise ValueError(
            f"Expected 569 x 30 breast-cancer detector matrix, found {breast_features.shape}."
        )
    return {
        "wine_quality_red": (wine_features, wine),
        "breast_cancer_wisconsin": (breast_features, breast),
    }


def write_source_manifest() -> pd.DataFrame:
    """Record public source URLs, identifiers, access date, and conditions."""
    accessed_on = datetime.now(timezone.utc).date().isoformat()
    manifest = pd.DataFrame([
        {
            "dataset": "wine_quality_red",
            "source_url": "https://archive.ics.uci.edu/dataset/186/wine+quality",
            "download_url": WINE_URL,
            "dataset_version": "UCI Machine Learning Repository dataset 186 archive",
            "accessed_on_utc": accessed_on,
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "data_use_conditions": "Sharing and adaptation permitted with appropriate credit; UCI website privacy/cookie terms also apply.",
            "recommended_citation": "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository.",
        },
        {
            "dataset": "breast_cancer_wisconsin",
            "source_url": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
            "download_url": BREAST_CANCER_URL,
            "dataset_version": "UCI Machine Learning Repository dataset 17 archive",
            "accessed_on_utc": accessed_on,
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "data_use_conditions": "Sharing and adaptation permitted with appropriate credit; UCI website privacy/cookie terms also apply.",
            "recommended_citation": "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository.",
        },
    ])
    output_path = PROJECT_ROOT / "results" / "tables" / "dataset_sources.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    return manifest


if __name__ == "__main__":
    wine = download_wine()
    breast = download_breast_cancer()
    write_source_manifest()
    print(f"Wine Quality (Red) rows/columns: {wine.shape}")
    print(f"Breast Cancer Wisconsin rows/columns: {breast.shape}")
    print(f"Saved source files in {RAW_DIR}")
