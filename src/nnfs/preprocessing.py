from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_preprocessor(
    X: pd.DataFrame,
    numerical_strategy: Literal[
        "mean", "median", "most_frequent", "constant"
    ] = "median",
    categorical_strategy: Literal["most_frequent", "constant"] = "most_frequent",
) -> ColumnTransformer:
    numerical_features = X.select_dtypes(include=["number"]).columns.to_list()
    categorical_features = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.to_list()
    numerical_imputer = SimpleImputer(strategy=numerical_strategy)
    numerical_scaler = StandardScaler()
    categorical_imputer = SimpleImputer(strategy=categorical_strategy)
    categorical_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    numerical_pipeline = Pipeline(
        [("imputer", numerical_imputer), ("scaler", numerical_scaler)]
    )
    categorical_pipeline = Pipeline(
        [("imputer", categorical_imputer), ("encoder", categorical_encoder)]
    )
    preprocessor = ColumnTransformer(
        [
            ("numerical_transformer", numerical_pipeline, numerical_features),
            ("categorical_transformer", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


def clean_dataset(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    X_copy = X.copy()
    y_copy = y.copy()
    if not X_copy.index.equals(y_copy.index):
        raise ValueError("X and y don't have matching indices")
    pd_types = pd.api.types
    if (
        not pd_types.is_numeric_dtype(y_copy)
        or pd_types.is_bool_dtype(y_copy)
        or pd_types.is_complex_dtype(y_copy)
    ):
        raise TypeError("Target (y) must contain real numerical values.")
    numeric_columns = X_copy.select_dtypes(include="number").columns.to_list()
    categorical_features = X_copy.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.to_list()
    all_cols = set(X_copy.columns)
    complex_cols = set(X_copy.select_dtypes(include="complex").columns)
    supported_cols = set(numeric_columns) | set(categorical_features)
    unsupported_cols = (all_cols - supported_cols) | complex_cols
    if unsupported_cols:
        raise TypeError(f"Unsupported feature columns: {unsupported_cols}")
    X_copy[numeric_columns] = X_copy[numeric_columns].replace([np.inf, -np.inf], np.nan)
    X_copy[categorical_features] = (
        X_copy[categorical_features]
        .astype("string")
        .astype(object)
        .where(X_copy[categorical_features].notna(), np.nan)
    )
    y_copy = y_copy.replace([np.inf, -np.inf], np.nan)
    mask = y_copy.notna()
    X_copy = X_copy.loc[mask]
    y_copy = y_copy.loc[mask]
    X_copy = X_copy.dropna(axis=1, how="all")
    if y_copy.shape[0] < 1:
        raise ValueError("No labels available to train model")
    if X_copy.shape[1] < 1:
        raise ValueError("No features available to train model")
    return (X_copy, y_copy)


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.7,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    if not np.isfinite(train_size) or not np.isfinite(val_size):
        raise ValueError("Train and val size should be finite non-zero numbers")
    if train_size <= 0 or val_size <= 0:
        raise ValueError("Train and val size should be positive non-zero numbers")
    if train_size + val_size >= 1:
        raise ValueError("No space left for test set.")
    if not X.index.equals(y.index):
        raise ValueError("X_y indexes not matched")
    if X.shape[0] < 3:
        raise ValueError("Fewer than 3 rows not allowed")
    temp_size = 1 - train_size
    relative_test_size = 1 - val_size / temp_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=temp_size, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size, random_state=random_state
    )
    return (X_train, X_val, X_test, y_train, y_val, y_test)


def transform_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    numerical_strategy: Literal[
        "mean", "median", "most_frequent", "constant"
    ] = "median",
    categorical_strategy: Literal["most_frequent", "constant"] = "most_frequent",
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    ColumnTransformer,
    list[str],
]:
    if X_train.shape[1] < 1:
        raise ValueError("At least one feature is required.")
    if not (
        X_train.columns.equals(X_val.columns) and X_train.columns.equals(X_test.columns)
    ):
        raise ValueError("Feature columns do not match across datasets.")
    preprocessor = create_preprocessor(
        X_train,
        numerical_strategy=numerical_strategy,
        categorical_strategy=categorical_strategy,
    )
    X_train_transformed = np.asarray(preprocessor.fit_transform(X_train), dtype=float)
    X_test_transformed = np.asarray(preprocessor.transform(X_test), dtype=float)
    X_val_transformed = np.asarray(preprocessor.transform(X_val), dtype=float)
    features = preprocessor.get_feature_names_out().tolist()
    datasets = (X_train_transformed, X_val_transformed, X_test_transformed)

    n_features = X_train_transformed.shape[1]

    if n_features < 1:
        raise ValueError("No features remain after preprocessing.")

    if not all(arr.shape[1] == n_features for arr in datasets):
        raise ValueError("Transformed feature dimensions do not match.")

    if len(features) != n_features:
        raise ValueError("Feature names do not match transformed dimensions.")

    # Validate numerical values
    if not all(np.isfinite(arr).all() for arr in datasets):
        raise ValueError("Transformed datasets contain NaN or infinite values.")

    return (
        X_train_transformed,
        X_val_transformed,
        X_test_transformed,
        preprocessor,
        features,
    )


def scale_target(
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    scale: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    StandardScaler | None,
]:
    y_train_raw = np.array(y_train, copy=True, dtype=float).reshape(-1, 1)
    y_val_raw = np.array(y_val, copy=True, dtype=float).reshape(-1, 1)
    y_test_raw = np.array(y_test, copy=True, dtype=float).reshape(-1, 1)
    datasets = (y_train_raw, y_val_raw, y_test_raw)

    if not all(arr.shape[0] > 0 for arr in datasets):
        raise ValueError("Each target set must contain at least one observation")

    if not all(np.isfinite(arr).all() for arr in datasets):
        raise ValueError("Target series contain NaN or infinite values.")
    if not scale:
        target_scaler = None
        y_train_scaled = y_train_raw.copy()
        y_val_scaled = y_val_raw.copy()
        y_test_scaled = y_test_raw.copy()
    else:
        target_scaler = StandardScaler()
        y_train_scaled = target_scaler.fit_transform(y_train_raw)
        y_val_scaled = target_scaler.transform(y_val_raw)
        y_test_scaled = target_scaler.transform(y_test_raw)
        scaled_datasets = (y_train_scaled, y_val_scaled, y_test_scaled)
        if not all(np.isfinite(arr).all() for arr in scaled_datasets):
            raise ValueError("Scaled target series contain NaN or infinite values.")
    return (
        y_train_scaled,
        y_val_scaled,
        y_test_scaled,
        y_train_raw,
        y_val_raw,
        y_test_raw,
        target_scaler,
    )

class PrepareDataResponse(TypedDict):
    # Processed features
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray

    # Training-ready targets
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray

    # Original unscaled targets
    y_train_raw: np.ndarray
    y_val_raw: np.ndarray
    y_test_raw: np.ndarray

    # Fitted preprocessing objects
    preprocessor: ColumnTransformer
    target_scaler: StandardScaler | None

    # Feature information
    feature_names: list[str]
    original_feature_count: int
    cleaned_feature_count: int
    processed_feature_count: int

    # Dataset statistics
    original_sample_count: int
    cleaned_sample_count: int
    removed_samples: int
    removed_features: int
    train_sample_count: int
    val_sample_count: int
    test_sample_count: int

def prepare_data(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.7,
    val_size: float = 0.15,
    numerical_strategy: Literal[
        "mean", "median", "most_frequent", "constant"
    ] = "median",
    categorical_strategy: Literal["most_frequent", "constant"] = "most_frequent",
    scale_y: bool = True,
    random_state: int = 42,
) -> PrepareDataResponse:
    original_sample_count = X.shape[0]
    original_feature_count = X.shape[1]
    X_cleaned, y_cleaned = clean_dataset(X, y)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X_cleaned,
        y_cleaned,
        train_size=train_size,
        val_size=val_size,
        random_state=random_state,
    )
    (
        X_train_transformed,
        X_val_transformed,
        X_test_transformed,
        preprocessor,
        features,
    ) = transform_features(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        numerical_strategy=numerical_strategy,
        categorical_strategy=categorical_strategy,
    )
    (
        y_train_scaled,
        y_val_scaled,
        y_test_scaled,
        y_train_raw,
        y_val_raw,
        y_test_raw,
        target_scaler,
    ) = scale_target(y_train=y_train, y_val=y_val, y_test=y_test, scale=scale_y)
    return {
        # Processed features
        "X_train": X_train_transformed,
        "X_val": X_val_transformed,
        "X_test": X_test_transformed,
        # Training-ready targets
        "y_train": y_train_scaled,
        "y_val": y_val_scaled,
        "y_test": y_test_scaled,
        # Original unscaled targets
        "y_train_raw": y_train_raw,
        "y_val_raw": y_val_raw,
        "y_test_raw": y_test_raw,
        # Fitted preprocessing objects
        "preprocessor": preprocessor,
        "target_scaler": target_scaler,
        # Feature information
        "feature_names": features,
        "original_feature_count": original_feature_count,
        "cleaned_feature_count": X_cleaned.shape[1],
        "processed_feature_count": X_train_transformed.shape[1],
        # Dataset statistics
        "original_sample_count": original_sample_count,
        "cleaned_sample_count": X_cleaned.shape[0],
        "removed_samples": original_sample_count - X_cleaned.shape[0],
        "removed_features": original_feature_count - X_cleaned.shape[1],
        "train_sample_count": X_train_transformed.shape[0],
        "val_sample_count": X_val_transformed.shape[0],
        "test_sample_count": X_test_transformed.shape[0],
    }
