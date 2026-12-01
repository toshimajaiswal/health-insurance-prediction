import pandas as pd

# Final feature order expected by the trained model
FEATURE_COLUMNS = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]

# Fixed encodings. These must be identical at training and prediction time,
# so they are hard-coded instead of being re-fitted with LabelEncoder.
# (They match what LabelEncoder produced on the full dataset: alphabetical order.)
SEX_MAP = {"female": 0, "male": 1}
SMOKER_MAP = {"no": 0, "yes": 1}
REGIONS = ["northeast", "northwest", "southeast", "southwest"]  # northeast = baseline


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts raw insurance data into model-ready format.
    Used BOTH during training and prediction, and gives the same
    encoding for a single row as for the full dataset.
    """
    df = df.copy()

    # Normalise text values ("Male ", "YES" -> "male", "yes")
    for col in ["sex", "smoker", "region"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # Fail loudly on unexpected categories instead of silently mis-encoding
    for col, allowed in [("sex", SEX_MAP), ("smoker", SMOKER_MAP), ("region", REGIONS)]:
        bad = set(df[col]) - set(allowed)
        if bad:
            raise ValueError(f"Unknown value(s) in '{col}': {sorted(bad)}")

    df["sex"] = df["sex"].map(SEX_MAP)
    df["smoker"] = df["smoker"].map(SMOKER_MAP)

    # One-hot encode region explicitly (drop 'northeast' as the baseline)
    for region in REGIONS[1:]:
        df[f"region_{region}"] = (df["region"] == region).astype(int)

    return df[FEATURE_COLUMNS]