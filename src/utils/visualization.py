import graphviz


def visualize_architecture(
    architecture: list[int],
    max_visible_neurons: int = 6,
) -> graphviz.Digraph:

    dot = graphviz.Digraph()

    dot.attr(
        rankdir="LR",
        bgcolor="transparent",
        splines="line",
        nodesep="0.25",
        ranksep="1.0",
    )

    dot.attr(
        "node",
        shape="circle",
        style="filled",
        fixedsize="true",
        width="0.3",
        height="0.3",
        color="transparent",
    )

    dot.attr(
        "edge",
        color="#94a3b8",
        arrowhead="none",
        penwidth="0.5",
    )

    # Create layers and neurons
    for i, neurons in enumerate(architecture):

        if i == 0:
            layer_name = "Input"
            color = "#3b82f6"

        elif i == len(architecture) - 1:
            layer_name = "Output"
            color = "#16a34a"

        else:
            layer_name = f"Hidden {i}"
            color = "#8b5cf6"

        visible_neurons = min(neurons, max_visible_neurons)

        subgraph = dot.subgraph(name=f"layer_{i}")

        assert subgraph is not None

        with subgraph as sub:
            sub.attr(rank="same")

            # Layer label
            sub.node(
                f"label_{i}",
                label=f"{layer_name}\n{neurons} neurons",
                shape="plaintext",
                fixedsize="false",
                style="",
                fontcolor="#94a3b8",
            )

            # Visible neurons
            for j in range(visible_neurons):
                sub.node(
                    f"{i}_{j}",
                    label="",
                    fillcolor=color,
                )

            # Indicate additional neurons
            if neurons > max_visible_neurons:
                sub.node(
                    f"ellipsis_{i}",
                    label="⋮",
                    shape="plaintext",
                    style="",
                    fontcolor="#94a3b8",
                )

            # Maintain vertical node ordering
            ordered_nodes = [
                f"label_{i}",
                *[f"{i}_{j}" for j in range(visible_neurons)],
            ]

            if neurons > max_visible_neurons:
                ordered_nodes.append(f"ellipsis_{i}")

            for first, second in zip(
                ordered_nodes, ordered_nodes[1:]
            ):
                sub.edge(first, second, style="invis")

    # Connect consecutive layers
    for i in range(len(architecture) - 1):

        current_neurons = min(
            architecture[i], max_visible_neurons
        )

        next_neurons = min(
            architecture[i + 1], max_visible_neurons
        )

        for j in range(current_neurons):
            for k in range(next_neurons):
                dot.edge(
                    f"{i}_{j}",
                    f"{i + 1}_{k}",
                )

    return dot