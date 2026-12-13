from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm


class NeuralNetwork:
    def __init__(self, arch, random_state=42):
        self._validate_architecture(arch)
        self._arch = tuple(arch)
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.init_params()

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0).astype(float)

    @staticmethod
    def loss(y, y_hat):
        return np.sum((y_hat - y) ** 2) / (2 * y.shape[0])

    @staticmethod
    def _validate_architecture(arch):
        if arch is None:
            raise ValueError("Architecture is requiered")

        if isinstance(arch, np.ndarray) and arch.ndim != 1:
            raise ValueError("Architecture must be one-dimensional")

        if not isinstance(arch, (list, tuple, np.ndarray)):
            raise ValueError("Invalid architecture type")

        if len(arch) < 2:
            raise ValueError("At least two layers are required")

        if any(
            isinstance(val, bool) or not isinstance(val, (int, np.integer))
            for val in arch
        ):
            raise ValueError("Layer sizes must be integers (no decimals or booleans)")

        if any(n <= 0 for n in arch):
            raise ValueError("Layer sizes must be non-zero and positive")

        if not isinstance(arch, (list, tuple, np.ndarray)):
            raise TypeError("Invalid architecture type")

        if isinstance(arch, np.ndarray) and arch.ndim != 1:
            raise ValueError("Architecture must be one-dimensional")

    @staticmethod
    def _validate_hyperparameters(lr, epochs, batch_size, patience, min_delta):
        if any(
            param is None for param in [lr, epochs, batch_size, patience, min_delta]
        ):
            raise ValueError(
                "Some required parameters are missing: *[lr, epochs, batch_size, patience, min_delta]"
            )
        if isinstance(lr, (bool, np.bool_)) or not isinstance(
            lr, (float, int, np.floating, np.integer)
        ):
            raise TypeError("Learning rate must be a number")
        if lr <= 0:
            raise ValueError("Learning rate must be positive")
        if isinstance(epochs, (bool, np.bool_)) or not isinstance(
            epochs, (int, np.integer)
        ):
            raise TypeError("Epoch must be an integer")
        if epochs <= 0:
            raise ValueError("Epochs must be positive")
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(
            batch_size, (int, np.integer)
        ):
            raise TypeError("Batch size must be an integer")
        if batch_size <= 0:
            raise ValueError("Invalid batch size")
        if isinstance(patience, (bool, np.bool_)) or not isinstance(
            patience, (int, np.integer)
        ):
            raise TypeError("Patience must be an integer")
        if patience <= 0:
            raise ValueError("Invalid patience")
        if isinstance(min_delta, (bool, np.bool_)) or not isinstance(
            min_delta, (float, int, np.floating, np.integer)
        ):
            raise TypeError("min_delta size must be a number")
        if min_delta < 0:
            raise ValueError("Invalid min_delta")
        if not np.isfinite(lr):
            raise ValueError("Learning rate (lr) should be finite")
        if not np.isfinite(min_delta):
            raise ValueError("min_delta should be finite")

    def _validate_X(self, X):

        if X is None:
            raise ValueError("X is required")

        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a numpy n-dimensional array")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")

        if not (
            np.issubdtype(X.dtype, np.integer) or np.issubdtype(X.dtype, np.floating)
        ):
            raise TypeError("X must have all numeric values")

        if X.ndim != 2 or X.shape[1] != self._arch[0]:
            raise ValueError("Invalid input shape")

        if len(X) == 0:
            raise ValueError("Empty dataset")

    def _validate_X_y(self, X, y):

        self._validate_X(X)

        if y is None:
            raise ValueError("y is required")

        if not isinstance(y, np.ndarray):
            raise TypeError("y must be a numpy n-dimensional array")

        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity")

        if not (
            np.issubdtype(y.dtype, np.integer) or np.issubdtype(y.dtype, np.floating)
        ):
            raise TypeError("y must have all numeric values")

        if y.ndim != 2 or y.shape != (X.shape[0], self._arch[-1]):
            raise ValueError("Invalid target shape")

    def _validate_training_data(self, X, y, X_val, y_val):

        if any(param is None for param in [X, y, X_val, y_val]):
            raise ValueError(
                "Some required parameters are missing: *[X, y, X_val, y_val]"
            )

        self._validate_X_y(X, y)
        self._validate_X_y(X_val, y_val)

    def init_params(self):

        self.weights = []
        self.biases = []

        for i in range(len(self._arch) - 1):
            fan_in = self._arch[i]
            fan_out = self._arch[i + 1]

            b = np.zeros((1, fan_out), dtype=float)
            self.biases.append(b)

            if i == len(self._arch) - 2:
                scaler = np.sqrt(2 / (fan_in + fan_out))  # Xavier Inilialization
            else:
                scaler = np.sqrt(2 / fan_in)  # HE Inilialization

            W = self.rng.standard_normal((fan_in, fan_out)) * scaler
            self.weights.append(W)

    def forward(self, X):
        A = X
        zs = []
        activations = [X]

        for i in range(len(self.weights)):
            Z = A @ self.weights[i] + self.biases[i]
            zs.append(Z)
            if i == len(self.weights) - 1:
                A = Z
            else:
                A = self.relu(Z)
            activations.append(A)

        cache = {"activations": activations, "zs": zs}

        return A, cache

    def backpropagation(self, y, y_hat, cache):

        activations = cache["activations"]
        zs = cache["zs"]

        n_layers = len(self.weights)
        m = y.shape[0]

        dw = [None] * n_layers
        db = [None] * n_layers

        # Initial gradient from the loss
        dA = (y_hat - y) / m

        for i in reversed(range(n_layers)):
            # Gradient through the activation function
            if i == n_layers - 1:
                dZ = dA
            else:
                dZ = dA * self.relu_derivative(zs[i])

            # Weight gradients
            dw[i] = activations[i].T @ dZ

            # Bias gradients
            db[i] = np.sum(dZ, axis=0, keepdims=True)

            # Propagate gradient to the previous layer
            if i > 0:
                dA = dZ @ self.weights[i].T

        return dw, db

    def gradient_descent(self, dw, db, lr):

        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i] - (lr * dw[i])
            self.biases[i] = self.biases[i] - (lr * db[i])

    def predict(self, X):
        self._validate_X(X)
        y_hat, _ = self.forward(X)
        return y_hat

    def fit(
        self,
        X,
        y,
        X_val,
        y_val,
        lr=0.001,
        epochs=100,
        batch_size=32,
        patience=10,
        min_delta=0.00001,
        early_stopping=True,
        epoch_callback=None,
        show_progress=True,
    ):
        self._validate_hyperparameters(lr, epochs, batch_size, patience, min_delta)
        self._validate_training_data(X, y, X_val, y_val)
        self.best_val_loss = np.inf
        wait = 0
        patience_reference = np.inf
        self.train_loss_history = []
        self.val_loss_history = []
        self.best_weights = [w.copy() for w in self.weights]
        self.best_biases = [b.copy() for b in self.biases]
        start_time = perf_counter()
        for epoch in tqdm(range(epochs), disable=not show_progress):
            indices = self.rng.permutation(len(X))
            X = X[indices]
            y = y[indices]
            for start in range(0, len(X), batch_size):
                end = start + batch_size
                y_hat, cache = self.forward(X[start:end])
                dw, db = self.backpropagation(y[start:end], y_hat, cache)
                self.gradient_descent(dw, db, lr)
            train_y_hat, _ = self.forward(X)
            train_L = self.loss(y, train_y_hat)
            self.train_loss_history.append(train_L)
            val_y_hat, cache = self.forward(X_val)
            val_L = self.loss(y_val, val_y_hat)
            self.val_loss_history.append(val_L)
            if not np.isfinite(train_L) or not np.isfinite(val_L):
                raise FloatingPointError("Training diverged. Reduce the learning rate.")
            if val_L < self.best_val_loss:
                self.best_val_loss = val_L
                self.best_weights = [w.copy() for w in self.weights]
                self.best_biases = [b.copy() for b in self.biases]
            if patience_reference - val_L > min_delta:
                patience_reference = val_L
                wait = 0
            else:
                wait += 1
            if epoch_callback is not None:
                epoch_callback(epoch + 1, epochs, float(train_L), float(val_L))
            if early_stopping and wait >= patience:
                break
        self.train_time = perf_counter() - start_time
        if early_stopping:
            self.weights = [w.copy() for w in self.best_weights]
            self.biases = [b.copy() for b in self.best_biases]

    def evaluate(self, X, y):
        self._validate_X_y(X, y)
        y_pred = self.predict(X)
        return {
            "val_loss": self.loss(y, y_pred),
            "MAE": mean_absolute_error(y, y_pred),
            "MSE": mean_squared_error(y, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
            "R2": r2_score(y, y_pred),
        }

    def count_parameters(self):
        columns = ["layer", "weights", "biases"]
        rows = []
        weights = biases = 0
        for i in range(len(self._arch) - 1):
            weights += self._arch[i] * self._arch[i + 1]
            biases += self._arch[i + 1]
            rows.append(
                [
                    f"{self._arch[i]!s}->{self._arch[i + 1]!s}",
                    self._arch[i] * self._arch[i + 1],
                    self._arch[i + 1],
                ]
            )
        rows.append(["Total", weights, biases])
        df = pd.DataFrame(rows, columns=columns)
        df["total"] = df["weights"] + df["biases"]
        return df

    def save(self, path="bin/model.npz"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        params = {"_arch": np.array(self._arch)}

        for i in range(len(self.weights)):
            params[f"W_{i}"] = self.weights[i]
            params[f"b_{i}"] = self.biases[i]

        np.savez(path, allow_pickle=False, **params)

        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path="bin/model.npz"):
        with np.load(path, allow_pickle=False) as data:
            _arch = data["_arch"].tolist()

            model = cls(_arch)

            for i in range(len(model.weights)):
                model.weights[i] = data[f"W_{i}"].copy()
                model.biases[i] = data[f"b_{i}"].copy()

        print(f"Model loaded from {path}")

        return model

    def summary(self):
        print("NeuralNetwork Summary")
        print("-------------------------------------")
        print(f"Architecture: {self._arch}")
        print(self.count_parameters())
        print("Hidden activation: ReLU")
        print("Output activation: Linear")
