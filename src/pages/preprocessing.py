from typing import Literal, cast

import streamlit as st

from nnfs.preprocessing import prepare_data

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
    value=70,
)

max_val_size = 100 - train_size - 5

val_size = st.slider(
    "Validation size",
    min_value=5,
    max_value=max(10, max_val_size),
    step=5,
    value=min(15, max_val_size),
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
CategoricalStrategy = Literal["most_frequent", "constant"]
numerical_strategy = cast(
    NumericalStrategy,
    missing_c1.selectbox(
        "Numerical imputation",
        ["mean", "median", "most_frequent", "constant"],
        index=1,
        format_func=lambda x: x.replace("_", " ").title(),
    ),
)

categorical_strategy = cast(
    CategoricalStrategy,
    missing_c2.selectbox(
        "Categorical imputation",
        ["most_frequent", "constant"],
        format_func=lambda x: x.replace("_", " ").title(),
    ),
)

st.subheader("Additional settings")
scale_y = st.checkbox("Enable target scaling", value=True)
st.text("Standardize target values to improve neural network training stability.")
random_state = st.number_input(
    "Random state", min_value=0, value=42, max_value=2**32 - 1, step=1
)

config = {
    "train_size": train_size / 100,
    "val_size": val_size / 100,
    "numerical_strategy": numerical_strategy,
    "categorical_strategy": categorical_strategy,
    "scale_y": scale_y,
    "random_state": random_state,
}

if st.button("Preprocess dataset", type="primary"):
    try:
        with st.spinner("Preprocessing dataset..."):
            prepared_data = prepare_data(X, y, **config)

    except (ValueError, TypeError) as e:
        st.error(f"Preprocessing failed: {e}")

    else:
        st.session_state["prepared_data"] = prepared_data
        st.session_state["preprocessing_config"] = config.copy()

prepared_data = st.session_state.get("prepared_data")
with st.container(border=True):
    st.subheader("Preprocessing results")
    if prepared_data is None:
        st.info("Run preprocessing to view results.")
        st.stop()
    st.success("Dataset preprocessed successfully")
    s_c1, s_c2 = st.columns(2)
    with s_c1.container(border=True):
        st.metric("Cleaned observations", 123, delta=-prepared_data["removed_samples"], delta_color="normal")
    with s_c1.container(border=True):
        st.metric("Removed features", 123)
    with s_c2.container(border=True):
        st.metric("Processed features", 123, delta="9 features", delta_color="normal")
    with s_c2.container(border=True):
        st.metric("Missing processed values", 123)
