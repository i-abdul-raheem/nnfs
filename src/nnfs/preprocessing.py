import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from typing import Literal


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
    X_copy[numeric_columns] = X_copy[numeric_columns].replace([np.inf, -np.inf], np.nan)
    y_copy = y_copy.replace([np.inf, -np.inf], np.nan)
    mask = y_copy.notna()
    X_copy = X_copy.loc[mask]
    y_copy = y_copy.loc[mask]
    return (X_copy, y_copy)
