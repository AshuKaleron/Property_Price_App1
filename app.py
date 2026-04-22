import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

st.set_page_config(page_title="Property Price Predictor", page_icon="🏠", layout="centered")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%); }
    .main .block-container { max-width: 800px; padding-top: 2rem; }
    h1 { background: linear-gradient(90deg, #00d2ff, #928dab); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .stButton>button { background: linear-gradient(90deg, #00d2ff, #3a7bd5); color: white; border: none; padding: 0.7rem 2rem; border-radius: 8px; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.title("🏠 Property Price Predictor")
st.markdown("*Enter residential property details to get an estimated market value (in Lakhs)*")

@st.cache_resource
def load_assets():
    asset_dir = 'outputs/step9'
    return {
        'model': joblib.load(os.path.join(asset_dir, 'best_model.pkl')),
        'model_name': joblib.load(os.path.join(asset_dir, 'best_model_name.pkl')),
        'scaler': joblib.load(os.path.join(asset_dir, 'standard_scaler.pkl')),
        'label_encoders': joblib.load(os.path.join(asset_dir, 'label_encoders.pkl')),
        'city_encoder': joblib.load(os.path.join(asset_dir, 'city_encoder.pkl')),
        'feature_cols': joblib.load(os.path.join(asset_dir, 'feature_columns.pkl')),
        'cluster_model': joblib.load(os.path.join(asset_dir, 'best_clustering_model.pkl')),
        'cluster_scaler': joblib.load(os.path.join(asset_dir, 'cluster_scaler.pkl')),
        'transform_log': pd.read_csv(os.path.join(asset_dir, 'transform_log.csv'), index_col=0)
    }

assets = load_assets()

col1, col2 = st.columns(2)
with col1:
    posted_by = st.selectbox("Posted By", ['Owner', 'Dealer', 'Builder'])
    bhk_rk = st.selectbox("Property Type", ['BHK', 'RK'])
    bhk_no = st.slider("Number of Rooms", min_value=1, max_value=10, value=2)
    sq_ft = st.number_input("Area (Square Feet)", min_value=100, max_value=10000, value=1000, step=50)

with col2:
    ready_to_move = st.selectbox("Ready to Move?", ["Yes", "No"])
    resale = st.selectbox("Resale Property?", ["Yes", "No"])
    rera = st.selectbox("RERA Approved?", ["Yes", "No"])
    city = st.text_input("City", value="Bangalore")

col3, col4 = st.columns(2)
with col3:
    latitude = st.number_input("Latitude", value=12.97, format="%.6f")
with col4:
    longitude = st.number_input("Longitude", value=77.59, format="%.6f")

if st.button("🔮 Predict Price"):
    with st.spinner("Running prediction pipeline..."):
        ready_val = 1 if ready_to_move == "Yes" else 0
        under_const_val = 1 if ready_to_move == "No" else 0
        resale_val = 1 if resale == "Yes" else 0
        rera_val = 1 if rera == "Yes" else 0
        
        posted_encoded = assets['label_encoders']['POSTED_BY'].transform([posted_by])[0]
        bhk_rk_encoded = assets['label_encoders']['BHK_OR_RK'].transform([bhk_rk])[0]
        
        city_encoded = assets['city_encoder']['city_means'].get(city, assets['city_encoder']['global_mean'])
        
        bhk_val = float(bhk_no)
        sqft_val = float(sq_ft)
        if assets['transform_log'].loc['BHK_NO.', 'transform'] == 'log1p': bhk_val = np.log1p(bhk_val)
        if assets['transform_log'].loc['SQUARE_FT', 'transform'] == 'log1p': sqft_val = np.log1p(sqft_val)
        
        cluster_features = ['BHK_NO.', 'SQUARE_FT', 'LATITUDE', 'LONGITUDE', 'UNDER_CONSTRUCTION', 'READY_TO_MOVE', 'RESALE', 'BHK_OR_RK', 'RERA']
        cluster_row = pd.DataFrame([{'BHK_NO.': bhk_val, 'SQUARE_FT': sqft_val, 'LATITUDE': latitude, 'LONGITUDE': longitude, 'UNDER_CONSTRUCTION': under_const_val, 'READY_TO_MOVE': ready_val, 'RESALE': resale_val, 'BHK_OR_RK': bhk_rk_encoded, 'RERA': rera_val}])[cluster_features]
        cluster_row_scaled = pd.DataFrame(assets['cluster_scaler'].transform(cluster_row), columns=cluster_features)
        cluster_label = assets['cluster_model'].predict(cluster_row_scaled)[0]
        
        raw_row = {'POSTED_BY': posted_encoded, 'UNDER_CONSTRUCTION': under_const_val, 'RERA': rera_val, 'BHK_NO.': bhk_val, 'BHK_OR_RK': bhk_rk_encoded, 'SQUARE_FT': sqft_val, 'READY_TO_MOVE': ready_val, 'RESALE': resale_val, 'LATITUDE': latitude, 'LONGITUDE': longitude, 'CITY_ENCODED': city_encoded, 'CLUSTER': cluster_label}
        final_df = pd.DataFrame([raw_row])
        
        continuous_cols = ['BHK_NO.', 'SQUARE_FT', 'LATITUDE', 'LONGITUDE', 'CITY_ENCODED']
        final_df[continuous_cols] = assets['scaler'].transform(final_df[continuous_cols])
        final_df = final_df[assets['feature_cols']]
        
        prediction_raw = assets['model'].predict(final_df)[0]
        if assets['transform_log'].loc['TARGET(PRICE_IN_LACS)', 'transform'] == 'log1p':
            prediction = np.expm1(prediction_raw)
        else:
            prediction = prediction_raw
        
        st.success(f"### 💰 Estimated Price: ₹ {max(0, prediction):.2f} Lakhs")
