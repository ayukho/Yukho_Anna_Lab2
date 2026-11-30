import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
TARGET_MAX = 200_000

NUMERIC_MEDIAN_COLUMNS = [
    "metro_distance_m",
    "kitchen_area",
    "living_area",
    "ceiling_height",
    "response_time_hours",
    "year_built",
    "description_length",
]

NUMERIC_MODE_COLUMNS = [
    "balcony",
    "max_tenants",
    "floor",
]

NUMERIC_COMPLETE_COLUMNS = [
    "floors_total",
    "rooms",
    "total_area",
    "distance_to_center_km",
]

ORDINAL_COLUMNS = [
    "renovation",
    "furniture",
]

ORDINAL_CATEGORIES = [
    ["без ремонта", "косметический", "евроремонт", "дизайнерский"],
    ["нет", "частично", "полностью"],
]

BINARY_COLUMNS = [
    "elevator",
    "appliances",
    "pets_allowed",
    "seller_type",
]

BINARY_CATEGORIES = [
    ["Нет", "Да"],
    ["Нет", "Да"],
    ["Нет", "Да"],
    ["агентство", "собственник"],
]

NOMINAL_COLUMNS = [
    "district",
    "house_type",
    "parking",
]


def clean_features(data):
    data = data.copy()

    data["house_type"] = (
        data["house_type"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace({
            r"^блоч.*": "блочный",
            r"^дерев.*": "деревянный",
            r"^кирпич.*": "кирпичный",
            r"^монолит.*": "монолитный",
            r"^панель.*": "панельный",
        }, regex=True)
    )

    data["publication_date"] = pd.to_datetime(
        data["publication_date"],
        dayfirst=True,
        errors="coerce"
    )

    data["floor"] = pd.to_numeric(data["floor"], errors="coerce").astype("Float64")
    data.loc[data["floor"] > data["floors_total"], "floor"] = pd.NA

    data["metro_distance_m"] = pd.to_numeric(
        data["metro_distance_m"],
        errors="coerce"
    ).astype("Float64")
    data.loc[data["metro_distance_m"] == 99999, "metro_distance_m"] = pd.NA

    center_in_meters = data["distance_to_center_km"] > 100
    data.loc[center_in_meters, "distance_to_center_km"] /= 1000

    living_above_total = data["living_area"] > data["total_area"]
    kitchen_above_total = data["kitchen_area"] > data["total_area"]
    areas_above_total = (
        data["living_area"] + data["kitchen_area"]
        > data["total_area"]
    )

    data.loc[living_above_total, "living_area"] = pd.NA
    data.loc[kitchen_above_total, "kitchen_area"] = pd.NA
    data.loc[areas_above_total, ["living_area", "kitchen_area"]] = pd.NA

    return data


def missing_flags(data):
    return data.isna().astype(int)


def build_preprocessing_pipeline():
    median_numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    mode_numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
    ])

    complete_numeric_pipeline = Pipeline([
        ("scaler", StandardScaler()),
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=ORDINAL_CATEGORIES,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=BINARY_CATEGORIES,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="unknown",
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    numeric_missing_columns = (
        NUMERIC_MEDIAN_COLUMNS + NUMERIC_MODE_COLUMNS
    )

    preprocessor = ColumnTransformer([
        ("unused", "drop", ["listing_id", "publication_date"]),
        ("numeric_median", median_numeric_pipeline, NUMERIC_MEDIAN_COLUMNS),
        ("numeric_mode", mode_numeric_pipeline, NUMERIC_MODE_COLUMNS),
        ("numeric_complete", complete_numeric_pipeline, NUMERIC_COMPLETE_COLUMNS),
        ("numeric_missing", FunctionTransformer(
            missing_flags,
            validate=False,
            feature_names_out="one-to-one",
        ), numeric_missing_columns),
        ("ordinal", ordinal_pipeline, ORDINAL_COLUMNS),
        ("ordinal_missing", FunctionTransformer(
            missing_flags,
            validate=False,
            feature_names_out="one-to-one",
        ), ORDINAL_COLUMNS),
        ("binary", binary_pipeline, BINARY_COLUMNS),
        ("nominal", nominal_pipeline, NOMINAL_COLUMNS),
    ], remainder="drop")

    pipeline = Pipeline([
        ("cleaning", FunctionTransformer(
            clean_features,
            validate=False,
            feature_names_out="one-to-one",
        )),
        ("preprocessor", preprocessor),
    ])

    return pipeline.set_output(transform="pandas")
