# ===============================
# Gaussian Mixture Model Deployment
# Breast Cancer Dataset
# ===============================

# Import libraries
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split


# ===============================
# Load Dataset
# ===============================

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target


# ===============================
# Feature Engineering
# ===============================

# Selecting important features

df_new = pd.DataFrame()

df_new["mean radius"] = df["mean radius"]
df_new["mean texture"] = df["mean texture"]
df_new["mean perimeter"] = df["mean perimeter"]
df_new["mean area"] = df["mean area"]

# Ratio feature (safe division)
df_new["radius_texture_ratio"] = (
    df["mean radius"] /
    df["mean texture"].replace(0, np.nan)
)

df_new["radius_texture_ratio"].fillna(
    0,
    inplace=True
)


# ===============================
# Scaling
# ===============================

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df_new)


# ===============================
# Train GMM Model
# ===============================

gmm = GaussianMixture(
    n_components=2,
    random_state=42
)

gmm.fit(scaled_data)


# ===============================
# Streamlit UI
# ===============================

st.title("Breast Cancer Clustering using GMM")

st.write(
    """
    Gaussian Mixture Model (Unsupervised ML)
    with Feature Engineering
    """
)


# User Inputs

radius = st.number_input(
    "Mean Radius",
    min_value=0.1
)

texture = st.number_input(
    "Mean Texture",
    min_value=0.1
)

perimeter = st.number_input(
    "Mean Perimeter",
    min_value=0.1
)

area = st.number_input(
    "Mean Area",
    min_value=0.1
)


# ===============================
# Prediction
# ===============================

if st.button("Predict Cluster"):

    # Feature Engineering for input
    
    radius_texture_ratio = (
        radius / texture 
        if texture != 0 
        else 0
    )


    user_data = pd.DataFrame(
        [[
            radius,
            texture,
            perimeter,
            area,
            radius_texture_ratio
        ]],
        columns=[
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "radius_texture_ratio"
        ]
    )


    # Scale input
    
    scaled_input = scaler.transform(
        user_data
    )


    # Predict cluster
    
    prediction = gmm.predict(
        scaled_input
    )


    st.success(
        f"Predicted Cluster : {prediction[0]}"
    )


    if prediction[0] == 0:
        st.info(
            "Cluster 0 : Similar type cancer group"
        )

    else:
        st.warning(
            "Cluster 1 : Different cancer pattern group"
        )


# ===============================
# Display Dataset
# ===============================

if st.checkbox("Show Dataset"):
    st.dataframe(df_new)