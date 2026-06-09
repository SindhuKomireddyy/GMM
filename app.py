import streamlit as st
import pickle
import pandas as pd


# load model

model = pickle.load(
    open(
        "models/gmm_model.pkl",
        "rb"
    )
)


scaler = pickle.load(
    open(
        "models/scaler.pkl",
        "rb"
    )
)


features = pickle.load(
    open(
        "models/features.pkl",
        "rb"
    )
)



st.title(
    "Gaussian Mixture Model App"
)


st.write(
    "Breast Cancer Data Clustering"
)



radius = st.number_input(
    "Mean Radius"
)


texture = st.number_input(
    "Mean Texture"
)



if st.button(
    "Predict Cluster"
):


    size_ratio = (
        radius / texture
    )


    data = pd.DataFrame(
        [[
            radius,
            texture,
            size_ratio
        ]],
        columns=[
            "mean_radius",
            "mean_texture",
            "size_ratio"
        ]
    )



    for col in features:

        if col not in data.columns:

            data[col]=0



    data=data[
        features
    ]



    scaled=scaler.transform(
        data
    )



    prediction=model.predict(
        scaled
    )


    st.success(
        f"Cluster : {prediction[0]}"
    )