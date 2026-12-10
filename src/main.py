import streamlit as st

st.set_page_config(
    page_title="NNFS AutoML Studio",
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
    pages.append(
        st.Page(
            "pages/analysis.py",
            title="Dataset Analysis",
            icon=":material/analytics:",
        )
    )

navigation = st.navigation(pages)
navigation.run()