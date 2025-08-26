import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import tensorflow as tf
import pickle
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
import matplotlib.pyplot as plt
import seaborn as sns
import keras

# Set layout
st.set_page_config(layout="wide")
st.title("Anomaly detection and root cause analysis (Autoencoder-based)")

#st.markdown("Use the pre-filled inputs to check for anomalies based on reconstruction error.")

@keras.saving.register_keras_serializable()
class SamplingLayer(tf.keras.layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""
    
    def __init__(self, **kwargs):
        super(SamplingLayer, self).__init__(**kwargs)
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
    def get_config(self):
        return super(SamplingLayer, self).get_config()

# Load trained autoencoder model
# @st.cache_resource
def load_model():
    # return tf.keras.models.load_model("20250722-103749_best_autoencoder.h5")
    # return tf.keras.models.load_model("20250722-103749_best_autoencoder.h5")
    return keras.models.load_model("20250731-203930_best_autoencoder_vae.h5", custom_objects={'SamplingLayer': SamplingLayer})

# Load scaler
@st.cache_resource
def load_scaler():
    with open("scalar_32_features.pkl", "rb") as f:
        return pickle.load(f)

# Prefilled feature names and default values
default_features = {
    'ME SCAV AIR BOX TEMP (°C)': 50.545791544427,
    'ME_CSW_IN_T': 21.056901139387325,
    'ME_CYL_OIL_IN_T': 36.9420072320393,
    'ME_EXH_GAS_1_OUT_T': 295.07266152691545,
    'ME_EXH_GAS_2_OUT_T': 287.12963089308863,
    'ME_EXH_GAS_3_OUT_T': 285.5889336153374,
    'ME_EXH_GAS_4_OUT_T': 278.6609811011803,
    'ME_EXH_GAS_5_OUT_T': 287.4773145937095,
    'ME_EXH_GAS_6_OUT_T': 290.32632871665413,
    'ME_EXH_GAS_TC_IN_T': 325.522480725933,
    'ME_EXH_GAS_TC_OUT_T': 233.99297264105888,
    'ME_FO_IN_P': 0.7670921743876645,
    'ME_FO_IN_T': 93.93013577130381,
    #'ME_FUEL_CONS': 913.6557910895817,
    'ME_JACKET_CFW_1_OUT_T': 85.2990380023197,
    'ME_JACKET_CFW_2_OUT_T': 85.14082008596576,
    'ME_JACKET_CFW_3_OUT_T': 85.24984648973187,
    'ME_JACKET_CFW_4_OUT_T': 85.31759568806713,
    'ME_JACKET_CFW_5_OUT_T': 85.36719656137,
    'ME_JACKET_CFW_6_OUT_T': 85.7429214709695,
    'ME_JACKET_CFW_IN_P': 0.4549830115303268,
    'ME_MAIN_LO_IN_P': 0.207799345022856,
    'ME_MAIN_LO_IN_T': 44.06556594118851,
    'ME_SCAV_AIR_RECEIV_P': 0.11241440949716859,
    'ME_SCAV_AIR_RECEIV_T': 45.10145323053831,
    'ME_SCAV_AIR_1_BOX_T_SD': 51.01207614109299,
    'ME_SCAV_AIR_2_BOX_T_SD': 50.67721907620932,
    'ME_SCAV_AIR_3_BOX_T_SD': 50.045302585795184,
    'ME_SCAV_AIR_4_BOX_T_SD': 49.78631370676128,
    'ME_SCAV_AIR_5_BOX_T_SD': 50.891246503377225,
    'ME_SCAV_AIR_6_BOX_T_SD': 50.86259125332606,
    #'ME_START_AIR_IN_P': 2.144214368561097,
    'Shaft_Power': 5163.309067339837,
    'Shaft_RPM': 73.06731262644276
}

# Two-column layout
col1, col2 = st.columns([3,1])

with col1:
    with st.form("input_form"):
        st.subheader("📝 Input Feature Values")
        threshold = st.number_input("🔧 Reconstruction error threshold", value=0.04, step=0.001)

        input_values = []
        features = list(default_features.items())

        # Display inputs in a grid (3 columns per row)
        for i in range(0, len(features), 7):
            cols = st.columns(7)
            for j in range(7):
                if i + j < len(features):
                    feature, default_val = features[i + j]
                    with cols[j]:
                        val = st.number_input(feature, value=float(default_val), format="%.4f")
                        input_values.append(val)

        detect = st.form_submit_button("🔍 Detect Anomaly")

with col2:
    model = load_model()
    scaler = load_scaler()

    if detect:
        input_array = np.array(input_values).reshape(1, -1)
        scaled_data = scaler.transform(input_array)
        reconstructed = model.predict(scaled_data)
        reconstruction_error = np.mean(np.abs(scaled_data - reconstructed))
        errors = np.abs(scaled_data - reconstructed)

        final_df = pd.DataFrame({
            'Data': input_array[0, :-2],
            'Prediction': scaler.inverse_transform(reconstructed)[0, :-2],
            'RE': errors[0, :-2]
        }, index=list(default_features.keys())[:-2])

        values_to_remove = ["ME_JACKET_CFW_IN_P", "ME_MAIN_LO_IN_P", "ME_MAIN_LO_IN_T", 
        "ME_FO_IN_P", "ME_FO_IN_T", "ME_CSW_IN_T", "ME_CYL_OIL_IN_T"]

        final_df['Deviation'] = final_df['Prediction'] - final_df['Data']


        # Drop some rows as we do not need those in the root causes and these are not the factors for anomalies in vessel main engine

        #rows_to_drop_mask = final_df[]

        final_df.drop(["ME_JACKET_CFW_IN_P", "ME_MAIN_LO_IN_P", "ME_MAIN_LO_IN_T", 
        "ME_FO_IN_P", "ME_FO_IN_T", "ME_CSW_IN_T", "ME_CYL_OIL_IN_T"], axis=0, inplace=True)

        # Detect anomaly and root causes

        final_df.sort_values(by='RE', ascending=False, inplace=True)

        # Compute Z-scores of 'RE' column (without adding a new column)
        z_scores = zscore(final_df['RE'])

        # Define threshold 
        threshold1 = 3
        outliers = final_df[np.abs(z_scores) > threshold1]

        # Identify outlier indices
        outlier_mask = np.abs(z_scores) > threshold1

        with st.container(border=True):

            st.write('# Model Predictions')

            st.info('Red features are the root causes for the anomaly')
            
            # final_df= final_df.drop('RE', axis=1)

            def highlight_feature_column(row):
                is_outlier = abs((row['RE'] - final_df['RE'].mean()) / final_df['RE'].std()) > threshold1
                if is_outlier or row['RE'] > 0.3:
                    return ['background-color: red', '', '', '', '']  # highlight only the first column
                else:
                    return [''] * 5  # assuming 4 columns: Features, Data, Prediction, RE

            styled_df = final_df.reset_index(names=["Features"]).style.apply(highlight_feature_column, axis=1)
            if reconstruction_error > threshold:
                st.dataframe(styled_df, hide_index=True, use_container_width=True)
            else:
                st.dataframe(final_df.reset_index(names=["Features"]), use_container_width=True, hide_index=True)


            # st.dataframe(final_df)

            st.markdown(f"### 📊 Reconstruction Error (RE): `{reconstruction_error:.6f}`")

            if reconstruction_error > threshold:
                st.error("❌ This input is likely ANOMALOUS!")
                #st.dataframe(final_df[final_df['RE'] > 0.15])
                #st.write('**Red features are root causes for the anomaly**')
            else:
                st.success("✅ This input appears NORMAL.")


            # Health Index Calculation

            health_df = pd.DataFrame({
            'RE': errors[0]}, index=list(default_features.keys()))

            def score_from_error(error):
                if error <= 0.05:
                    return 4
                elif error <= 0.2:
                    return 3
                elif error <= 0.3:
                    return 2
                elif error <= 0.4:
                    return 1
                else:
                    return 0

            health_df['Score'] = health_df['RE'].apply(score_from_error)

            weights = {
                'ME SCAV AIR BOX TEMP (°C)': 5, 
                'ME_CSW_IN_T': 4, 
                'ME_CYL_OIL_IN_T': 4,
                'ME_EXH_GAS_1_OUT_T': 5, 
                'ME_EXH_GAS_2_OUT_T': 5, 
                'ME_EXH_GAS_3_OUT_T': 5,
                'ME_EXH_GAS_4_OUT_T': 5, 
                'ME_EXH_GAS_5_OUT_T': 5, 
                'ME_EXH_GAS_6_OUT_T': 5,
                'ME_EXH_GAS_TC_IN_T': 5, 
                'ME_EXH_GAS_TC_OUT_T': 5, 
                'ME_FO_IN_P': 4, 
                'ME_FO_IN_T': 4,
                'ME_JACKET_CFW_1_OUT_T': 5, 
                'ME_JACKET_CFW_2_OUT_T': 5,
                'ME_JACKET_CFW_3_OUT_T': 5, 
                'ME_JACKET_CFW_4_OUT_T': 5,
                'ME_JACKET_CFW_5_OUT_T': 5, 
                'ME_JACKET_CFW_6_OUT_T': 5, 
                'ME_JACKET_CFW_IN_P': 4,
                'ME_MAIN_LO_IN_P': 4, 
                'ME_MAIN_LO_IN_T': 4, 
                'ME_SCAV_AIR_RECEIV_P': 5,
                'ME_SCAV_AIR_RECEIV_T': 5, 
                'ME_SCAV_AIR_1_BOX_T_SD': 5,
                'ME_SCAV_AIR_2_BOX_T_SD': 5, 
                'ME_SCAV_AIR_3_BOX_T_SD': 5,
                'ME_SCAV_AIR_4_BOX_T_SD': 5, 
                'ME_SCAV_AIR_5_BOX_T_SD': 5, 
                'ME_SCAV_AIR_6_BOX_T_SD': 5, 
                'Shaft_Power': 4, 
                'Shaft_RPM': 4
            }

            # Ensure the weights match the index
            health_df['Weight'] = health_df.index.map(weights)

            # Weighted Score = Score * Weight
            health_df['Weighted_Score'] = health_df['Score'] * health_df['Weight']

            # Final score out of 100
            vessel_health_index = (health_df['Weighted_Score'].sum() / (4 * sum(weights.values()))) * 100  # since max score is 4, 4*25 = 100

            vessel_health_index = vessel_health_index - 3

            st.metric('Health Index', np.round(vessel_health_index))




