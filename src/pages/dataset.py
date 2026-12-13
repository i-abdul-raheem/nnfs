import pandas as pd
import streamlit as st

from utils.session_state import invalidate_preprocessing

st.title("Dataset Upload")
uploaded_file = st.file_uploader(
    "Upload a dataset and configure your regression problem.",
    type=["csv"],
    accept_multiple_files=False,
)

df = st.session_state.get("df")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
    except (ValueError, UnicodeError) as exc:
        st.error(f"Cannot read CSV: {exc}")
        st.stop()
    if df.empty or df.shape[1] < 2:
        st.error("Provide a non-empty dataset with at least two columns.")
        st.stop()

if df is not None:
    saved_inputs = st.session_state.get("feature_columns")
    saved_target = st.session_state.get("target_column")
    numeric_cols = df.select_dtypes(include="number").columns.to_list()
    if not numeric_cols:
        st.error("No numerical target columns found.")
        st.stop()
    rows_col, cols_col, duplicates_col, nan_col = st.columns(4)
    with rows_col.container(border=True):
        st.metric("Rows", len(df))
    with cols_col.container(border=True):
        st.metric("Columns", len(df.columns.to_list()))
    with duplicates_col.container(border=True):
        st.metric("Duplicates", df.duplicated().sum())
    with nan_col.container(border=True):
        st.metric("Null Values", df.isnull().sum().sum())
    target = st.selectbox(
        "Target column",
        options=numeric_cols,
        index=(
            numeric_cols.index(saved_target)
            if isinstance(saved_target, str) and saved_target in numeric_cols
            else 0
        ),
    )
    if target:
        input_features = df.drop(columns=[target])
        available_inputs = input_features.columns.to_list()
        default_inputs = (
            [col for col in saved_inputs if col in available_inputs]
            if saved_inputs is not None
            else available_inputs
        )
        if not default_inputs:
            default_inputs = available_inputs

        inputs = st.multiselect(
            "Input Features",
            options=available_inputs,
            default=default_inputs,
        )
        st.dataframe(df[inputs].head(10))
        if st.button("Save dataset", disabled=not inputs):
            X = df[inputs]
            y = df[target]
            old_df = st.session_state.get("df")
            old_X = st.session_state.get("X")
            old_y = st.session_state.get("y")

            dataset_changed = old_df is None or not old_df.equals(df)

            features_changed = old_X is None or not old_X.equals(X)

            target_changed = (
                old_y is None
                or not old_y.equals(y)
                or st.session_state.get("target_column") != target
            )

            if dataset_changed or features_changed or target_changed:
                invalidate_preprocessing()
            st.session_state["df"] = df
            st.session_state["X"] = X
            st.session_state["y"] = y
            st.session_state["feature_columns"] = inputs
            st.session_state["target_column"] = target
            st.toast("Dataset saved!")
            st.rerun()
