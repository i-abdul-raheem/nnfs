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

navigation = st.navigation(pages)
navigation.run()
