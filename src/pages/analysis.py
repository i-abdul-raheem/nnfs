import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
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
X = st.session_state["X"].replace([np.inf, -np.inf], np.nan)
y = st.session_state["y"].replace([np.inf, -np.inf], np.nan)
inputs = st.session_state["feature_columns"]
target = st.session_state["target_column"]
st.title("Exploratory Data Analysis")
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

with categorical_tab.container():
    if not categorical_features:
        st.info("No categorical input features found.")
    else:
        c_tab_feature = st.selectbox(
            "Select a categorical feature", categorical_features
        )
        feature_data = X[c_tab_feature].value_counts()
        if feature_data.sum() == 0:
            st.info("This feature contains only missing values.")
        else:
            feature_dataframe = pd.DataFrame(
                {
                    "Count": feature_data,
                    "Percentage": (feature_data / feature_data.sum() * 100).round(2),
                }
            )
            categorical_tab_c1, categorical_tab_c2, categorical_tab_c3 = (
                categorical_tab.columns(3)
            )
            with categorical_tab.container():
                with categorical_tab_c1.container(), st.container(border=True):
                    st.metric("Unique values", X[c_tab_feature].nunique())
                with categorical_tab_c2.container(), st.container(border=True):
                    st.metric("Most frequent", str(feature_data.idxmax()))
                with categorical_tab_c3.container(), st.container(border=True):
                    st.metric("Frequency", feature_data.max())

            with categorical_tab.container(border=True):
                st.subheader("Category distribution (Top 20)")
                st.bar_chart(feature_data.head(20), horizontal=True)

            with categorical_tab.container():
                st.subheader("Frequency table")
                st.dataframe(
                    feature_dataframe,
                    column_config={
                        "Percentage": st.column_config.NumberColumn(format="%.2f%%")
                    },
                )

with target_tab.container():
    if not target:
        st.info("No target was selected.")
    else:
        st.subheader(f"Target: {target}")
        target_desc = y.describe()
        st.dataframe(target_desc.to_frame())
        target_tab_c1, target_tab_c2 = target_tab.columns(2)
        target_data = y.dropna()
        missing_targets = y.isna().sum()
        if missing_targets > 0:
            st.warning(
                f"{missing_targets} samples have missing target values "
                "and will be excluded during preprocessing."
            )
        with target_tab.container():
            with target_tab_c1.container():
                with st.container(border=True):
                    st.metric("Mean", f"{target_desc['mean']:.2f}")
                with st.container(border=True):
                    st.metric("Minimum", f"{target_desc['min']:.2f}")
                with st.container(border=True):
                    st.metric("Median", f"{target_desc['50%']:.2f}")
                if target_data.empty:
                    st.error("The target contains no valid observations.")
                else:
                    with st.container(border=True):
                        st.subheader("Target Distribution")
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.hist(
                            target_data, bins=30, edgecolor="none", color=plot_color
                        )
                        ax.set_xlabel(target)
                        ax.set_ylabel("Frequency")
                        ax.grid(axis="y")
                        ax.set_axisbelow(True)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
            with target_tab_c2.container():
                with st.container(border=True):
                    st.metric("Standard Deviation", f"{target_desc['std']:.2f}")
                with st.container(border=True):
                    st.metric("Maximum", f"{target_desc['max']:.2f}")
                with st.container(border=True):
                    st.metric("Missing Values", y.isna().sum())
                if target_data.empty:
                    st.error("The target contains no valid observations.")
                else:
                    with st.container(border=True):
                        st.subheader("Box Plot")
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.boxplot(
                            target_data,
                            orientation="horizontal",
                            patch_artist=True,
                            boxprops={"facecolor": plot_color, "alpha": 0.6},
                            medianprops={"color": "#F59E0B"},
                        )
                        ax.set_xlabel(target)
                        ax.grid(axis="x")
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

with correlation_tab:
    if not numerical_features:
        st.info("No numerical input features found.")
    else:
        correlation_data = pd.concat(
            [X[numerical_features], y],
            axis=1,
        )

        corr = correlation_data.corr()

        # Correlation matrix
        with st.container(border=True):
            st.subheader("Correlation Matrix")

            fig, ax = plt.subplots(figsize=(12, 10))

            im = ax.imshow(
                corr,
                cmap="RdBu",
                vmin=-1,
                vmax=1,
                aspect="auto",
            )

            ax.set_xticks(range(len(corr.columns)))
            ax.set_yticks(range(len(corr.columns)))

            ax.set_xticklabels(
                corr.columns,
                rotation=90,
                fontsize=8,
            )

            ax.set_yticklabels(
                corr.columns,
                fontsize=8,
            )

            if len(corr.columns) <= 15:
                for i in range(len(corr.columns)):
                    for j in range(len(corr.columns)):
                        value = corr.iloc[i, j]

                        if pd.notna(value):
                            ax.text(
                                j,
                                i,
                                f"{value:.2f}",
                                ha="center",
                                va="center",
                                color="white" if abs(value) > 0.6 else "#262730",
                                fontsize=8,
                            )

            fig.colorbar(im, ax=ax, label="Correlation")
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

        # Feature correlations with the target
        target_corr = corr[target].drop(index=target).dropna()

        target_corr = target_corr.reindex(
            target_corr.abs().sort_values(ascending=False).index
        )

        if target_corr.empty:
            st.info("No valid target correlations found.")

        else:
            with st.container(border=True):
                st.subheader("Feature Correlation with Target")

                chart_data = target_corr.head(20).sort_values()

                colors = [
                    plot_color if value >= 0 else "#EF4444" for value in chart_data
                ]

                fig, ax = plt.subplots(figsize=(10, max(4, len(chart_data) * 0.4)))

                ax.barh(
                    chart_data.index,
                    chart_data.values,
                    color=colors,
                )

                ax.axvline(
                    0,
                    color=text_color,
                    linewidth=0.8,
                )

                ax.set_xlim(-1, 1)
                ax.set_xlabel("Pearson Correlation")
                ax.grid(axis="x")
                ax.set_axisbelow(True)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # Target correlation table
            st.subheader("Target Correlation Table")

            correlation_df = pd.DataFrame(
                {
                    "Feature": target_corr.index,
                    "Correlation": target_corr.values.round(4),
                    "Absolute Correlation": (target_corr.abs().values.round(4)),
                }
            )

            st.dataframe(
                correlation_df,
                hide_index=True,
            )

            st.caption(
                "Pearson correlation measures linear relationships. "
                "Low correlation does not necessarily mean a feature "
                "is irrelevant to a neural network."
            )
