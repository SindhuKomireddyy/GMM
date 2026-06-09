# ======================================
# Train Gaussian Mixture Model (GMM)
# Breast Cancer Dataset
# ======================================


# Import libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


# ======================================
# Load Dataset
# ======================================

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)


# ======================================
# Feature Engineering
# ======================================

features = pd.DataFrame()

features["mean radius"] = df["mean radius"]
features["mean texture"] = df["mean texture"]
features["mean perimeter"] = df["mean perimeter"]
features["mean area"] = df["mean area"]


# New engineered feature
features["radius_texture_ratio"] = (
    df["mean radius"] /
    df["mean texture"].replace(0, np.nan)
)

features["radius_texture_ratio"] = (
    features["radius_texture_ratio"].fillna(0)
)


# ======================================
# Scaling
# ======================================

scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    features
)


# ======================================
# Train GMM Model
# ======================================

model = GaussianMixture(
    n_components=2,
    covariance_type="full",
    random_state=42
)

model.fit(
    scaled_features
)


# ======================================
# Save Model and Scaler
# ======================================

pickle.dump(
    model,
    open("gmm_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("scaler.pkl", "wb")
)


print(
    "GMM Model and Scaler saved successfully!"
)