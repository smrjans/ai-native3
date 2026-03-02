from __future__ import annotations

import pandas as pd
import streamlit as st

from src.common import load_config
from src.inference.predictor import Predictor
from src.models.registry import load_bundle


@st.cache_resource
def load_predictor() -> Predictor:
    cfg = load_config('src/config/default.yaml').raw
    bundle = load_bundle(cfg['paths']['model_path'])
    return Predictor(bundle=bundle, config=cfg)


def main() -> None:
    st.set_page_config(page_title='DeviceHealthAI', layout='wide')
    st.title('DeviceHealthAI Forecast Demo')
    st.write('Upload recent telemetry history and generate a 3-hour forecast (2160 steps).')

    up = st.file_uploader('Upload CSV/Parquet with recent history', type=['csv', 'parquet'])
    if up is None:
        st.info('Awaiting input file.')
        return

    if up.name.endswith('.csv'):
        df = pd.read_csv(up)
    else:
        df = pd.read_parquet(up)

    device_id = st.text_input('Device ID', value=str(df['device_id'].iloc[-1]))
    if st.button('Run Forecast'):
        predictor = load_predictor()
        preds = predictor.predict(device_id=device_id, history_df=df)
        st.subheader('Forecast Preview')
        st.dataframe(preds.head(30))

        for target in preds['target_name'].unique().tolist():
            p = preds[preds['target_name'] == target]
            st.line_chart(p.set_index('forecast_timestamp')['yhat'], use_container_width=True)


if __name__ == '__main__':
    main()
