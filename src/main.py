import streamlit as st

st.set_page_config(
    page_title="AutoML Studio",
    layout="wide",
)

pages = [
    st.Page(
        "pages/dataset.py",
        title="Dataset Upload",
        icon=":material/upload_file:",
    )
]

if st.session_state.get("df") is not None:
    pages.extend(
        [
            st.Page(
                "pages/analysis.py",
                title="Auto EDA",
                icon=":material/analytics:",
            ),
            st.Page(
                "pages/preprocessing.py",
                title="Data Preprocessing",
                icon=":material/tune:",
            ),
            st.Page(
                "pages/model_configuration.py",
                title="Model Configuration",
                icon=":material/account_tree:",
            ),
        ]
    )

if st.session_state.get("model_config") is not None and st.session_state.get("prepared_data") is not None:
    pages.append(st.Page("pages/training.py", title="Model Training", icon=":material/model_training:"))
if st.session_state.get("trained_model") is not None and st.session_state.get("prepared_data") is not None:
    pages.extend([
        st.Page("pages/evaluation.py", title="Model Evaluation", icon=":material/monitoring:"),
        st.Page("pages/prediction.py", title="Prediction & Export", icon=":material/download:"),
    ])
navigation = st.navigation(pages)
navigation.run()
