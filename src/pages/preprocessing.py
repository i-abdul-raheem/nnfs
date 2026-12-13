from typing import Literal, cast

import numpy as np
import pandas as pd
import streamlit as st

from nnfs.preprocessing import PrepareDataResponse
from nnfs.preprocessing import prepare_data
from utils.session_state import invalidate_preprocessing

saved_settings = st.session_state.get("preprocessing_settings") or {}
saved_config = st.session_state.get("preprocessing_config")
st.title("Data Preprocessing")
st.text("Configure and prepare your dataset for neural network training.")

if st.session_state.get("df") is None:
    st.error("Dataset not uploaded yet. Please upload a dataset.")
    st.stop()
if st.session_state.get("X") is None:
    st.error("No features selected")
    st.stop()
if st.session_state.get("y") is None:
    st.error("No target selected")
    st.stop()
df = st.session_state["df"]
X = st.session_state["X"]
y = st.session_state["y"]
inputs = st.session_state["feature_columns"]
target = st.session_state["target_column"]

with st.container():
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.metric("Total observations", X.shape[0])
    with c1.container(border=True):
        st.metric("Missing feature values", X.isna().sum().sum())
    with c2.container(border=True):
        st.metric("Selected features", len(inputs))
    with c2.container(border=True):
        st.metric("Missing target values", y.isna().sum())

st.subheader("Dataset splitting")
train_size = st.slider(
    "Training size",
    min_value=50,
    max_value=90,
    step=5,
    value=round(saved_settings.get("train_size", 0.7) * 100),
)

max_val_size = 100 - train_size - 5

val_size = st.slider(
    "Validation size",
    min_value=5,
    max_value=max(10, max_val_size),
    step=5,
    value=min(
        round(saved_settings.get("val_size", 0.15) * 100),
        max_val_size,
    ),
    disabled=max_val_size == 5,
)

if max_val_size == 5:
    val_size = 5

test_size = 100 - train_size - val_size
st.markdown(
    f"""
    <div style="
        display: flex;
        height: 32px;
        border-radius: 6px;
        overflow: hidden;
        color: white;
        text-align: center;
        line-height: 32px;
        font-weight: 500;
    ">
        <div style="width: {train_size}%; background: #2563eb;">
            {train_size}%
        </div>
        <div style="width: {val_size}%; background: #d97706;">
            {val_size}%
        </div>
        <div style="width: {test_size}%; background: #16a34a;">
            {test_size}%
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)

c1.markdown(":blue[● Training]")
c2.markdown(":orange[● Validation]")
c3.markdown(":green[● Testing]")

st.subheader("Missing value handling")
missing_c1, missing_c2 = st.columns(2)
NumericalStrategy = Literal["mean", "median", "most_frequent", "constant"]
numerical_options = ["mean", "median", "most_frequent", "constant"]
CategoricalStrategy = Literal["most_frequent", "constant"]
categorical_options = ["most_frequent", "constant"]
numerical_strategy = cast(
    NumericalStrategy,
    missing_c1.selectbox(
        "Numerical imputation",
        ["mean", "median", "most_frequent", "constant"],
        index=numerical_options.index(
            cast(str, saved_settings.get("numerical_strategy", "median"))
        ),
        format_func=lambda x: x.replace("_", " ").title(),
    ),
)

categorical_strategy = cast(
    CategoricalStrategy,
    missing_c2.selectbox(
        "Categorical imputation",
        ["most_frequent", "constant"],
        index=categorical_options.index(
            cast(str, saved_settings.get("categorical_strategy", "most_frequent"))
        ),
        format_func=lambda x: x.replace("_", " ").title(),
    ),
)

st.subheader("Additional settings")
scale_y = st.checkbox(
    "Enable target scaling",
    value=saved_settings.get("scale_y", True),
)
st.text("Standardize target values to improve neural network training stability.")
random_state = st.number_input(
    "Random state",
    min_value=0,
    value=saved_settings.get("random_state", 42),
    max_value=2**32 - 1,
    step=1,
)

config = {
    "train_size": train_size / 100,
    "val_size": val_size / 100,
    "numerical_strategy": numerical_strategy,
    "categorical_strategy": categorical_strategy,
    "scale_y": scale_y,
    "random_state": random_state,
}

st.session_state["preprocessing_settings"] = config.copy()

if st.session_state.get("prepared_data") is not None and saved_config != config:
    invalidate_preprocessing()

    st.warning(
        "Preprocessing configuration has changed. Please preprocess your dataset again."
    )

if st.button("Preprocess dataset", type="primary"):
    invalidate_preprocessing()
    try:
        with st.spinner("Preprocessing dataset..."):
            result = prepare_data(X, y, **config)

    except (ValueError, TypeError) as e:
        st.error(f"Preprocessing failed: {e}")

    else:
        st.session_state["prepared_data"] = result
        st.session_state["preprocessing_config"] = config.copy()
        st.rerun()

prepared_data: PrepareDataResponse | None = st.session_state.get("prepared_data")
with st.container():
    st.subheader("Preprocessing results")
    if prepared_data is None:
        st.info("Run preprocessing to view results.")
        st.stop()
    st.success("Dataset preprocessed successfully")
    s_c1, s_c2 = st.columns(2)
    with s_c1.container(border=True):
        st.metric(
            "Cleaned observations",
            prepared_data["cleaned_sample_count"],
            delta=f"-{prepared_data['removed_samples']} observations",
            delta_color="normal",
        )
    with s_c1.container(border=True):
        st.metric("Removed features", prepared_data["removed_features"])
    with s_c2.container(border=True):
        st.metric(
            "Processed features",
            prepared_data["processed_feature_count"],
            delta=f"{prepared_data['processed_feature_count'] - prepared_data['original_feature_count']:+d} features",
            delta_color="normal",
        )
    with s_c2.container(border=True):
        datasets = (
            prepared_data["X_train"],
            prepared_data["X_val"],
            prepared_data["X_test"],
        )
        missing_values = sum(np.isnan(dataset).sum() for dataset in datasets)
        st.metric("Missing processed values", int(missing_values))

    st.subheader("Dataset distribution")
    cleaned_sample_count = prepared_data["cleaned_sample_count"]
    train_sample_perc = (
        (prepared_data["train_sample_count"]) / cleaned_sample_count * 100
    )
    val_sample_perc = (prepared_data["val_sample_count"]) / cleaned_sample_count * 100
    test_sample_perc = (prepared_data["test_sample_count"]) / cleaned_sample_count * 100
    dist_c1, dist_c2, dist_c3 = st.columns(3)
    with dist_c1.container(border=True):
        st.metric("Training", prepared_data["train_sample_count"])
        st.caption(f"{train_sample_perc:.2f}%")
    with dist_c2.container(border=True):
        st.metric("Validation", prepared_data["val_sample_count"])
        st.caption(f"{val_sample_perc:.2f}%")
    with dist_c3.container(border=True):
        st.metric("Testing", prepared_data["test_sample_count"])
        st.caption(f"{test_sample_perc:.2f}%")
    dist_df = pd.DataFrame(
        [
            [
                "Training",
                prepared_data["X_train"].shape,
                prepared_data["y_train"].shape,
            ],
            [
                "Validation",
                prepared_data["X_val"].shape,
                prepared_data["y_val"].shape,
            ],
            [
                "Testing",
                prepared_data["X_test"].shape,
                prepared_data["y_test"].shape,
            ],
        ],
        columns=["Dataset", "Feature Shape", "Target Shape"],
    )
    st.dataframe(dist_df, hide_index=True)

    train_tab, val_tab, test_tab = st.tabs(["Training", "Validation", "Testing"])
    # Train Tab
    tt1, tt2 = train_tab.columns(2)
    with tt1.container():
        st.metric("Observations", prepared_data["X_train"].shape[0])
    with tt2.container():
        st.metric("Features", prepared_data["X_train"].shape[1])
    train_tab_df = pd.DataFrame(
        prepared_data["X_train"], columns=prepared_data["feature_names"]
    )
    train_tab_df[f"{target} (processed)"] = prepared_data["y_train"].ravel()
    train_tab.dataframe(data=train_tab_df.head(20))

    # Val Tab
    vt1, vt2 = val_tab.columns(2)
    with vt1.container():
        st.metric("Observations", prepared_data["X_val"].shape[0])
    with vt2.container():
        st.metric("Features", prepared_data["X_val"].shape[1])
    val_tab_df = pd.DataFrame(
        prepared_data["X_val"], columns=prepared_data["feature_names"]
    )
    val_tab_df[f"{target} (processed)"] = prepared_data["y_val"].ravel()
    val_tab.dataframe(data=val_tab_df.head(20))

    # Test Tab
    testt1, testt2 = test_tab.columns(2)
    with testt1.container():
        st.metric("Observations", prepared_data["X_test"].shape[0])
    with testt2.container():
        st.metric("Features", prepared_data["X_test"].shape[1])
    test_tab_df = pd.DataFrame(
        prepared_data["X_test"], columns=prepared_data["feature_names"]
    )
    test_tab_df[f"{target} (processed)"] = prepared_data["y_test"].ravel()
    test_tab.dataframe(data=test_tab_df.head(20))

with st.expander(f"Transformed features names ({len(prepared_data['feature_names'])})"):
    for i, name in enumerate(prepared_data["feature_names"], start=1):
        st.text(f"{i}. {name}")
