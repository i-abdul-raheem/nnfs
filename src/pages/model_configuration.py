from nnfs.hyperparameters import generate_combos
from copy import deepcopy
from math import ceil
from typing import TypedDict, Literal, cast
import streamlit as st

from nnfs.preprocessing import PrepareDataResponse
from utils.visualization import visualize_architecture
from utils.session_state import invalidate_model, invalidate_training


class CalculateParameterResponse(TypedDict):
    total_weights: int
    total_biases: int
    total_parameters: int
    total_neurons: int
    total_layers: int
    hidden_layers: int


def calculate_parameters(arch: list[int]) -> CalculateParameterResponse:
    if len(arch) < 2:
        raise ValueError("Architecture requires input and output layers.")

    if any(n <= 0 for n in arch):
        raise ValueError("Each layer must contain at least one neuron.")

    total_neurons = sum(arch)
    total_layers = len(arch)
    hidden_layers = total_layers - 2
    total_weights = sum(arch[i] * arch[i + 1] for i in range(len(arch) - 1))
    total_biases = sum(arch[1:])
    total_parameters = total_biases + total_weights

    return {
        "total_weights": total_weights,
        "total_biases": total_biases,
        "total_parameters": total_parameters,
        "total_neurons": total_neurons,
        "total_layers": total_layers,
        "hidden_layers": hidden_layers,
    }


settings = st.session_state.get("preprocessing_settings")
config = st.session_state.get("preprocessing_config")
prepared_data: PrepareDataResponse | None = st.session_state.get("prepared_data")

st.title("Model Configuration")
st.text("Configure your neural network architecture and training settings.")

if prepared_data is None:
    st.error("Complete the preprocessing to configure the model")
    st.stop()
if config is None or config != settings:
    st.error("Complete the preprocessing to configure the model")
    st.stop()


saved_settings = st.session_state.get("model_settings") or {}
saved_config = st.session_state.get("model_config")
saved_hidden_layers = saved_settings.get("hidden_layers", [32])
saved_single = saved_settings.get("single_mode", {})
saved_grid = saved_settings.get("grid_mode", {})
saved_early = saved_settings.get("early_stopping", {})

c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.metric("Input Neurons", prepared_data["X_train"].shape[1])
with c1.container(border=True):
    st.metric("Training Samples", prepared_data["X_train"].shape[0])

with c2.container(border=True):
    st.metric("Output Neurons", prepared_data["y_train"].shape[1])
with c2.container(border=True):
    st.metric("Validation Samples", prepared_data["X_val"].shape[0])

with c3.container(border=True):
    st.metric("Processed Features", prepared_data["processed_feature_count"])
with c3.container(border=True):
    st.metric("Testing Samples", prepared_data["X_test"].shape[0])

h_number = st.selectbox(
    "Number of hidden layers", list(range(1, 11)),
    index=len(saved_hidden_layers) - 1,
    key="model_hidden_count",
)
hidden_layers: list[int] = []
for i in range(h_number):
    hidden_layers.append(
        st.number_input(
            f"Hidden Layer {i + 1}",
            min_value=1,
            max_value=128,
            value=saved_hidden_layers[i] if i < len(saved_hidden_layers) else 32,
            step=1,
            key=f"hidden_layer_{i + 1}",
        )
    )

input_neurons = prepared_data["X_train"].shape[1]
output_neurons = prepared_data["y_train"].shape[1]

architecture = [input_neurons, *hidden_layers, output_neurons]
st.text("Architecture:")
st.code(str(architecture), language="python")

st.graphviz_chart(
    visualize_architecture(architecture, max_visible_neurons=6),
    width="stretch",
)


parameters: CalculateParameterResponse = calculate_parameters(arch=architecture)
st.subheader("Model Complexity")
pc1, pc2, pc3 = st.columns(3)
with pc1.container(border=True):
    st.metric("Total Weights", parameters["total_weights"])
with pc1.container(border=True):
    st.metric("Total Neurons", parameters["total_neurons"])

with pc2.container(border=True):
    st.metric("Total Biases", parameters["total_biases"])
with pc2.container(border=True):
    st.metric("Total Layers", parameters["total_layers"])

with pc3.container(border=True):
    st.metric("Trainable Parameters", parameters["total_parameters"])
with pc3.container(border=True):
    st.metric("Hidden Layers", parameters["hidden_layers"])

st.subheader("Early Stopping")
early_stopping = st.toggle(
    "Enable early stopping", value=saved_early.get("enabled", True),
    key="model_early_stopping",
)
patience = st.number_input(
    "Patience",
    value=saved_early.get("patience", 10),
    key="model_patience",
    min_value=1,
    max_value=1000,
    step=1,
    disabled=not early_stopping,
)
st.caption(
    "Number of consecutive epochs without sufficient improvement before stopping."
)
min_delta = st.number_input(
    "Minimum Improvement (Min Delta)",
    value=saved_early.get("min_delta", 0.00001),
    key="model_min_delta",
    min_value=0.0,
    max_value=1.0,
    step=0.00001,
    format="%.5f",
    disabled=not early_stopping,
)
st.caption("Minimum decrease in validation loss considered an improvement.")

st.subheader("Training Hyperparameters")
training_modes = ["single_mode", "grid_mode"]
training_mode = cast(
    Literal["single_mode", "grid_mode"],
    st.radio(
        "Training Mode",
        training_modes,
        index=training_modes.index(saved_settings.get("training_mode", "single_mode")),
        horizontal=True,
        format_func=lambda mode: {
            "single_mode": "Single Model",
            "grid_mode": "Grid Search",
        }[mode],
        key="model_training_mode",
    ),
)

training_samples = prepared_data["X_train"].shape[0]
batch_options = [2**i for i in range(9) if 2**i <= training_samples]
default_batch = max(size for size in batch_options if size <= 32)
single_settings = deepcopy(saved_single)
grid_settings = deepcopy(saved_grid)
config_valid = True

if training_mode == "single_mode":
    lr = st.number_input(
        "Learning Rate",
        value=saved_single.get("lr", 0.001),
        key="single_lr",
        min_value=0.0001,
        max_value=0.1,
        format="%.4f",
        step=0.0001,
    )
    st.caption("Controls the magnitude of parameter updates.")
    epochs = st.number_input(
        "Epochs", value=saved_single.get("epochs", 100),
        min_value=1, max_value=1000, key="single_epochs",
    )
    st.caption("Maximum number of passes through the training dataset.")
    saved_batch = saved_single.get("batch_size", default_batch)
    if saved_batch not in batch_options:
        saved_batch = default_batch
    if st.session_state.get("single_batch_size", saved_batch) not in batch_options:
        st.session_state["single_batch_size"] = saved_batch
    batch_size = st.selectbox(
        "Batch Size", batch_options, index=batch_options.index(saved_batch),
        key="single_batch_size",
    )
    st.caption("Number of observations processed before each parameter update.")

    thc1, thc2 = st.columns(2)
    updates_per_epoch = ceil(prepared_data["X_train"].shape[0] / batch_size)
    with thc1.container(border=True):
        st.metric("Updates per epoch", updates_per_epoch)
    with thc2.container(border=True):
        st.metric("Maximum total updates", updates_per_epoch * epochs)
    single_settings = {"lr": lr, "epochs": epochs, "batch_size": batch_size}
    hyperparameters = single_settings.copy()
else:
    learning_rates = st.multiselect(
        "Learning Rates",
        options=[0.0001, 0.001, 0.005, 0.01, 0.05, 0.1],
        default=saved_grid.get("lr", [0.001, 0.01]),
        key="grid_lr",
    )
    epoch_options = st.multiselect(
        "Epochs",
        options=[50, 100, 200, 500, 1000],
        default=saved_grid.get("epochs", [100, 200]),
        key="grid_epochs",
    )
    default_batch_sizes = [size for size in [16, 32, 64] if size in batch_options] or [max(batch_options)]
    saved_batch_sizes = saved_grid.get("batch_size", default_batch_sizes)
    valid_batch_sizes = [size for size in saved_batch_sizes if size in batch_options]
    if saved_batch_sizes and not valid_batch_sizes:
        valid_batch_sizes = default_batch_sizes
    if any(size not in batch_options for size in st.session_state.get("grid_batch_sizes", [])):
        st.session_state["grid_batch_sizes"] = valid_batch_sizes
    batch_sizes = st.multiselect(
        "Batch Sizes", options=batch_options, default=valid_batch_sizes,
        key="grid_batch_sizes",
    )
    params_grid = {
        "lr": learning_rates,
        "epochs": epoch_options,
        "batch_size": batch_sizes,
    }
    combos = generate_combos(params_grid)
    if len(combos) == 0:
        config_valid = False
        st.error("Select at least one value for every hyperparameter.")
    elif len(combos) > 30:
        st.warning("Large grid search. Training may be computationally expensive.")
    maximum_total_updates = sum(
        ceil(prepared_data["X_train"].shape[0] / combo["batch_size"]) * combo["epochs"]
        for combo in combos
    )
    grid_c1, grid_c2 = st.columns(2)
    with grid_c1.container(border=True):
        st.metric("Total Combinations", len(combos))
    with grid_c2.container(border=True):
        st.metric("Maximum Total Updates", maximum_total_updates)

    grid_settings = deepcopy(params_grid)
    hyperparameters = deepcopy(params_grid)

# Preserve both modes independently, even before saving the configuration.
early_stopping_settings = {
    "enabled": early_stopping,
    "patience": patience,
    "min_delta": min_delta,
}
model_settings = {
    "hidden_layers": hidden_layers,
    "training_mode": training_mode,
    "single_mode": single_settings,
    "grid_mode": grid_settings,
    "early_stopping": early_stopping_settings,
}
st.session_state["model_settings"] = deepcopy(model_settings)

model_config = {
    "architecture": architecture,
    "training_mode": training_mode,
    "hyperparameters": hyperparameters,
    "early_stopping": early_stopping_settings,
}

# Invalidate stale configurations and refresh dynamic navigation.
if saved_config is not None and (saved_config != model_config or not config_valid):
    invalidate_model()
    st.session_state["model_config_changed"] = True
    st.rerun()

if st.session_state.get("model_config_changed"):
    st.warning("Model configuration has changed. Please save the configuration again.")

st.divider()
if st.button(
    "Save Model Configuration",
    type="primary",
    disabled=not config_valid,
    width="stretch",
):
    if st.session_state.get("model_config") != model_config:
        invalidate_training()
    st.session_state["model_config"] = deepcopy(model_config)
    st.session_state.pop("model_config_changed", None)
    st.rerun()

if st.session_state.get("model_config") is not None:
    st.success("Model configuration saved successfully.")
