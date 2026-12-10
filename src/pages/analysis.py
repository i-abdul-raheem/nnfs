import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

is_dark = st.context.theme.type == "dark"

text_color = "#FAFAFA" if is_dark else "#262730"
grid_color = "#444444" if is_dark else "#DDDDDD"
plot_color = "#60A5FA" if is_dark else "#2563EB"

plt.rcParams.update(
    {
        "savefig.transparent": True,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "axes.edgecolor": text_color,
        "axes.labelcolor": text_color,
        "axes.titlecolor": text_color,
        "xtick.color": text_color,
        "ytick.color": text_color,
        "text.color": text_color,
        "grid.color": grid_color,
        "grid.alpha": 0.3,
        "boxplot.boxprops.color": text_color,
        "boxplot.whiskerprops.color": text_color,
        "boxplot.capprops.color": text_color,
        "boxplot.flierprops.markeredgecolor": text_color,
    }
)

if st.session_state.get("df") is None:
    st.error("Dataset not uploaded yet. Please upload a dataset.")
    st.stop()
df = st.session_state["df"]
X = st.session_state["X"]
y = st.session_state["y"]
inputs = st.session_state["feature_columns"]
target = st.session_state["target_column"]
st.title("Dataset Analysis")
st.text("Automatically analyze the selected input features.")
c1, c2, c3, c4 = st.columns(4)
numerical_features = X.select_dtypes(include="number").columns.to_list()
categorical_features = X.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.to_list()
with c1.container(border=True):
    st.metric("Total Features", len(inputs))
with c2.container(border=True):
    st.metric("Numerical", len(numerical_features))
with c3.container(border=True):
    st.metric(
        "Categorical",
        len(categorical_features),
    )
with c4.container(border=True):
    missing = X.isna().sum().sum()
    st.metric(
        "Missing Values (%)",
        f"{(missing / X.size) * 100:.2f}%",
    )

st.subheader("Feature overview")
feature_overview = pd.DataFrame(
    {
        "Feature": X.columns,
        "Data Type": X.dtypes.astype(str).to_numpy(),
        "Missing (%)": (X.isna().mean() * 100).round(2).to_numpy(),
        "Unique": X.nunique().to_numpy(),
    }
)
st.dataframe(feature_overview)

numerical_tab, categorical_tab, target_tab, correlation_tab = st.tabs(
    ["Numerical", "Categorical", "Target", "Correlation"]
)

with numerical_tab.container():
    if not numerical_features:
        st.info("No numerical input features found.")
    else:
        desc = X[numerical_features].describe()
        st.dataframe(desc)
        n_tab_feature = st.selectbox("Select a numerical feature", numerical_features)
        feature_data = X[n_tab_feature].dropna()
        numerical_tab_c1, numerical_tab_c2 = numerical_tab.columns(2)
        with numerical_tab_c1.container():
            with st.container(border=True):
                st.metric("Mean", f"{desc[n_tab_feature]['mean']:.2f}")
            with st.container(border=True):
                st.metric("Minimum", f"{desc[n_tab_feature]['min']:.2f}")
            with st.container(border=True):
                st.subheader("Distribution")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(feature_data, bins=30, edgecolor="none", color=plot_color)
                ax.set_xlabel(n_tab_feature)
                ax.set_ylabel("Frequency")
                ax.grid(axis="y")
                ax.set_axisbelow(True)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        with numerical_tab_c2.container():
            with st.container(border=True):
                st.metric("Standard Deviation", f"{desc[n_tab_feature]['std']:.2f}")
            with st.container(border=True):
                st.metric("Maximum", f"{desc[n_tab_feature]['max']:.2f}")
            with st.container(border=True):
                st.subheader("Box Plot")

                fig, ax = plt.subplots(figsize=(6, 4))

                ax.boxplot(
                    feature_data,
                    orientation="horizontal",
                    patch_artist=True,
                    boxprops={"facecolor": plot_color, "alpha": 0.6},
                    medianprops={"color": "#F59E0B"},
                )
                ax.set_xlabel(n_tab_feature)
                ax.grid(axis="x")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
