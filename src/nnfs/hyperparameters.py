from itertools import product

from src.nnfs.NeuralNetwork import NeuralNetwork

import numpy as np
import pandas as pd


def generate_combos(params_grid):
    cols = params_grid.keys()
    grid = list(product(*params_grid.values()))
    grid_search = []
    for params in grid:
        grid_search.append(dict(zip(cols, params)))
    return grid_search


def train_hyperparameters(arch, params_grid, X, y, X_val, y_val):
    rows = []
    best_model = None
    best_params = None
    best_score = -np.inf
    best_row = []
    for params in generate_combos(params_grid):
        nn = NeuralNetwork(arch)
        nn.fit(X, y, X_val, y_val, **params)
        metrics = dict(nn.evaluate(X_val, y_val))
        if metrics["R2"] > best_score:
            best_score = metrics["R2"]
            best_params = {**params}
            best_model = nn
            if len(best_row) > 0:
                best_row.pop()
            best_row.append(dict(metrics, **params))
        rows.append(dict(metrics, **params))
    df = pd.DataFrame(
        rows, columns=["val_loss", "MAE", "MSE", "RMSE", "R2", *params_grid.keys()]
    )
    best_df = pd.DataFrame(
        best_row, columns=["val_loss", "MAE", "MSE", "RMSE", "R2", *params_grid.keys()]
    )
    return best_model, best_params, best_score, df, best_df
