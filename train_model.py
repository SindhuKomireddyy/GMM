import pandas as pd
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
# create models folder
os.makedirs(
    "models",
    exist_ok=True
)
# Load dataset
df = pd.read_csv(
    "data/breast_cancer.csv"
)
# clean column names
df.columns = (
    df.columns
    .str.lower()
    .str.replace(" ", "_")
)
print(df.columns)
# ---------------------
# Feature Engineering
# ---------------------
# Remove id column
if "id" in df.columns:
    df = df.drop(
        "id",
        axis=1
    )
# Remove diagnosis(target)
if "diagnosis" in df.columns:
    df = df.drop(
        "diagnosis",
        axis=1
    )
# remove empty columns
df = df.dropna(
    axis=1,
    how="all"
)
# New engineered feature
df["size_ratio"] = (
    df["radius_mean"] /
    df["texture_mean"]
)
# Missing values
df = df.fillna(
    df.mean()
)
features = df.columns.tolist()
# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(
    df
)
# GMM model
model = GaussianMixture(
    n_components=2,
    random_state=42
)
model.fit(
    X_scaled
)
clusters = model.predict(
    X_scaled
)
print(
    "Clusters:",
    set(clusters)
)
# Save model
pickle.dump(
    model,
    open(
        "models/gmm_model.pkl",
        "wb"
    )
)
# Save scaler
pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)
# Save features
pickle.dump(
    features,
    open(
        "models/features.pkl",
        "wb"
    )
)
print(
    "GMM Model Trained Successfully"
)