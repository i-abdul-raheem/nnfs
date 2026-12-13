from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from nnfs.workflow import predict_dataframe

st.title('Prediction & Export')
st.text('Use your trained model on new data or download it for offline inference.')
model = st.session_state.get('trained_model')
data = st.session_state.get('prepared_data')
if model is None or data is None:
    st.info('Train a model first.')
    st.stop()
required = list(data['preprocessor'].feature_names_in_)
st.write('Required input columns:', required)
mode = st.radio('Prediction input', ['Single observation', 'CSV file'], horizontal=True)
frame = None
if mode == 'Single observation':
    source = st.session_state['X']
    with st.form('prediction_form'):
        row = {}
        for col in required:
            if pd.api.types.is_numeric_dtype(source[col]) and not pd.api.types.is_bool_dtype(source[col]):
                value = pd.to_numeric(source[col], errors='coerce').replace([np.inf,-np.inf],np.nan).median()
                row[col] = st.number_input(str(col), value=float(value) if pd.notna(value) else 0.0)
            else:
                row[col] = st.text_input(str(col))
        if st.form_submit_button('Predict'):
            frame = pd.DataFrame([row])
else:
    upload = st.file_uploader('Upload prediction CSV', type=['csv'])
    if upload is not None and st.button('Predict uploaded rows'):
        try:
            frame = pd.read_csv(upload, sep=None, engine='python')
        except (ValueError, UnicodeError) as exc:
            st.error(f'Cannot read CSV: {exc}')
if frame is not None:
    st.session_state.pop('predictions', None)
    try:
        result = frame.copy()
        name = 'prediction'
        while name in result.columns:
            name = '_' + name
        result[name] = predict_dataframe(model, data, frame)
        st.session_state['predictions'] = result
    except (ValueError, TypeError, FloatingPointError) as exc:
        st.error(f'Prediction failed: {exc}')
if st.session_state.get('predictions') is not None:
    result = st.session_state['predictions']
    st.dataframe(result.head(100), hide_index=True)
    st.download_button('Download predictions', result.to_csv(index=False), 'predictions.csv', 'text/csv')
st.divider()
st.subheader('Export trained model')
st.caption('Includes NumPy weights, fitted feature transformer, target scaler and metadata. Only load joblib files from trusted sources.')
if st.button('Prepare model download'):
    weights = BytesIO()
    np.savez_compressed(weights, _arch=np.array(model._arch),
        **{f'W_{i}':w for i,w in enumerate(model.weights)},
        **{f'b_{i}':b for i,b in enumerate(model.biases)})
    preprocessing = BytesIO()
    joblib.dump({'preprocessor':data['preprocessor'],'target_scaler':data['target_scaler']}, preprocessing)
    output = BytesIO()
    with ZipFile(output,'w',ZIP_DEFLATED) as archive:
        archive.writestr('model.npz',weights.getvalue())
        archive.writestr('preprocessing.joblib',preprocessing.getvalue())
        archive.writestr('metadata.json',json.dumps({'required_features':required,'target':st.session_state.get('target_column'),
            'architecture':list(model._arch),'feature_names':data['feature_names']},indent=2))
    st.download_button('Download model bundle', output.getvalue(), 'nnfs_model.zip','application/zip')
