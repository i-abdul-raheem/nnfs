"""Training, evaluation and inference for the Streamlit regression workflow."""
from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from nnfs.NeuralNetwork import NeuralNetwork


def candidates(config):
    params = config['hyperparameters']
    if config['training_mode'] == 'single_mode':
        return [dict(params)]
    if config['training_mode'] != 'grid_mode':
        raise ValueError('Unknown training mode.')
    keys = ('lr', 'epochs', 'batch_size')
    return [dict(zip(keys, values)) for values in product(*(params[k] for k in keys))]


def original_predictions(model, data, X):
    prediction = model.predict(X)
    scaler = data['target_scaler']
    if scaler is not None:
        prediction = scaler.inverse_transform(prediction)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Predictions are not finite.')
    return prediction.ravel()


def regression_metrics(actual, predicted):
    actual = np.asarray(actual).ravel()
    predicted = np.asarray(predicted).ravel()
    mse = float(mean_squared_error(actual, predicted))
    return {'MAE': float(mean_absolute_error(actual, predicted)), 'MSE': mse,
            'RMSE': float(np.sqrt(mse)),
            'R2': float(r2_score(actual, predicted)) if actual.size >= 2 else np.nan}


def train_models(data, config, seed=42, on_progress=None):
    trials = candidates(config)
    if not trials or len(trials) > 30:
        raise ValueError('Select between 1 and 30 training configurations.')
    arch = config['architecture']
    if arch[0] != data['X_train'].shape[1] or arch[-1] != 1:
        raise ValueError('Architecture does not match the prepared regression dataset.')
    if sum(a*b+b for a,b in zip(arch, arch[1:])) > 2_000_000:
        raise ValueError('Model exceeds the 2 million parameter limit.')
    early = config['early_stopping']
    best, best_params, best_score = None, None, np.inf
    rows = []
    for i, params in enumerate(trials):
        model = NeuralNetwork(arch, random_state=seed)
        try:
            def report(epoch, total, train_loss, val_loss):
                if on_progress is not None:
                    on_progress(i, len(trials), epoch, total, train_loss, val_loss)
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                model.fit(data['X_train'], data['y_train'], data['X_val'], data['y_val'],
                          **params, patience=early['patience'], min_delta=early['min_delta'],
                          early_stopping=early['enabled'], epoch_callback=report,
                          show_progress=False)
                pred = original_predictions(model, data, data['X_val'])
                metrics = regression_metrics(data['y_val_raw'], pred)
            if not np.isfinite(metrics['RMSE']):
                raise FloatingPointError('Validation RMSE is not finite.')
            rows.append({'trial': i+1, **params, **metrics, 'epochs_run':len(model.train_loss_history),
                         'seconds': model.train_time, 'status': 'OK'})
            if metrics['RMSE'] < best_score:
                best, best_params, best_score = model, dict(params), metrics['RMSE']
        except (FloatingPointError, OverflowError) as exc:
            rows.append({'trial': i+1, **params, 'status': f'Failed: {exc}'})
    if best is None:
        raise FloatingPointError('All training trials diverged. Reduce the learning rate or scale the target.')
    return best, {'best_params':best_params, 'validation_rmse':best_score, 'trials':pd.DataFrame(rows)}


def predict_dataframe(model, data, frame):
    preprocessor = data['preprocessor']
    required = list(preprocessor.feature_names_in_)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f'Missing required feature columns: {missing}')
    X = frame.loc[:, required].copy()
    if X.empty:
        raise ValueError('Provide at least one observation.')
    # Match the cleaning conventions used when fitting the transformer.
    for name, _, columns in preprocessor.transformers_:
        if name == 'numerical_transformer':
            for col in columns:
                X[col] = pd.to_numeric(X[col], errors='raise').replace([np.inf, -np.inf], np.nan)
        elif name == 'categorical_transformer':
            for col in columns:
                values = X[col]
                X[col] = values.astype('string').astype(object).where(values.notna(), np.nan)
    transformed = np.asarray(preprocessor.transform(X), dtype=float)
    return original_predictions(model, data, transformed)
