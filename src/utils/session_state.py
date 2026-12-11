import streamlit as st


def invalidate_model() -> None:
    keys = (
        "model_config",
        "trained_model",
        "training_results",
        "evaluation_results",
        "predictions",
    )

    for key in keys:
        st.session_state.pop(key, None)


def invalidate_preprocessing() -> None:
    keys = (
        "prepared_data",
        "preprocessing_config",
    )

    for key in keys:
        st.session_state.pop(key, None)

    invalidate_model()
