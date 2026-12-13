import numpy as np
import pandas as pd
import streamlit as st
from nnfs.workflow import original_predictions, regression_metrics

st.title('Model Evaluation')
st.text('Evaluate the selected model on the held-out test dataset.')
data = st.session_state.get('prepared_data')
model = st.session_state.get('trained_model')
if data is None or model is None:
    st.info('Train a model first.')
    st.stop()
if st.button('Evaluate on test set', type='primary'):
    try:
        pred = original_predictions(model, data, data['X_test'])
        actual = data['y_test_raw'].ravel()
        metrics = regression_metrics(actual, pred)
        baseline = regression_metrics(actual, np.full(actual.shape, data['y_train_raw'].mean()))
        st.session_state['evaluation_results'] = {'metrics':metrics,'baseline':baseline,
            'predictions':pd.DataFrame({'Actual':actual,'Predicted':pred,'Residual':actual-pred})}
    except (ValueError, FloatingPointError) as exc:
        st.error(f'Evaluation failed: {exc}')
results = st.session_state.get('evaluation_results')
if results is None:
    st.info('Run evaluation after choosing your final model. Avoid tuning on test results.')
    st.stop()
for col, (name, value) in zip(st.columns(4), results['metrics'].items()):
    col.metric(name, f'{value:.4g}' if np.isfinite(value) else 'N/A')
st.caption('All error metrics use the original target units (MSE uses squared units).')
st.dataframe(pd.DataFrame({'Neural network':results['metrics'],'Mean baseline':results['baseline']}))
frame = results['predictions']
chart = frame.sample(min(len(frame), 5000), random_state=42)
st.subheader('Actual vs predicted')
st.scatter_chart(chart, x='Actual', y='Predicted')
st.subheader('Residuals vs predicted')
st.scatter_chart(chart, x='Predicted', y='Residual')
st.dataframe(frame.head(100), hide_index=True)
st.download_button('Download test predictions', frame.to_csv(index=False), 'test_predictions.csv', 'text/csv')
