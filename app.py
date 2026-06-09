import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import joblib

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ----------------------
# PAGE CONFIG
# ----------------------

st.set_page_config(
    page_title="PCA Project",
    layout="wide"
)

st.title("Principal Component Analysis")

# ----------------------
# MODEL SAVE
# ----------------------

SAVE_PATH = "models/save"

os.makedirs(
    SAVE_PATH,
    exist_ok=True
)

MODEL_FILE = os.path.join(
    SAVE_PATH,
    "pca_model.pkl"
)

# ----------------------
# DATA
# ----------------------

@st.cache_data
def load_data():

    iris = load_iris()

    return pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )


df = load_data()

# ----------------------
# SIDEBAR
# ----------------------

components = st.sidebar.slider(
    "Number of Components",
    2,
    df.shape[1],
    2
)

# ----------------------
# SCALE
# ----------------------

scaler = StandardScaler()

scaled = scaler.fit_transform(
    df
)

# ----------------------
# PCA TRAIN
# ----------------------

model = PCA(
    n_components=components
)

transformed = model.fit_transform(
    scaled
)

joblib.dump(
    model,
    MODEL_FILE
)

# ----------------------
# TABS
# ----------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Dataset",
    "EDA",
    "Prediction",
    "Projection",
    "Visualization",
    "Saved Model"
])

# =====================
# DATASET
# =====================

with tab1:

    st.header("Dataset")

    st.dataframe(df)

# =====================
# EDA
# =====================

with tab2:

    st.header("EDA")

    st.write(df.describe())

    st.subheader(
        "Correlation"
    )

    st.dataframe(
        df.corr()
    )

# =====================
# PREDICTION
# =====================

with tab3:

    st.header(
        "Transform New Data"
    )

    user_input = []

    for col in df.columns:

        value = st.slider(
            col,
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())
        )

        user_input.append(
            value
        )

    if st.button(
        "Transform"
    ):

        sample = np.array(
            user_input
        ).reshape(
            1,
            -1
        )

        sample_scaled = scaler.transform(
            sample
        )

        prediction = model.transform(
            sample_scaled
        )

        st.subheader(
            "Principal Components"
        )

        for i in range(
            components
        ):

            st.metric(
                f"PC{i+1}",
                round(
                    prediction[0][i],
                    3
                )
            )

# =====================
# PROJECTION
# =====================

with tab4:

    st.header(
        "Projected Dataset"
    )

    cols = []

    for i in range(
        components
    ):
        cols.append(
            f"PC{i+1}"
        )

    projection = pd.DataFrame(
        transformed,
        columns=cols
    )

    st.dataframe(
        projection
    )

    csv = projection.to_csv(
        index=False
    )

    st.download_button(
        "Download Projection",
        csv,
        "pca_projection.csv"
    )

# =====================
# VISUALIZATION
# =====================

with tab5:

    st.header(
        "Visualization"
    )

    fig = plt.figure(
        figsize=(8,6)
    )

    plt.scatter(
        transformed[:,0],
        transformed[:,1]
    )

    plt.xlabel(
        "PC1"
    )

    plt.ylabel(
        "PC2"
    )

    plt.title(
        "PCA Projection"
    )

    st.pyplot(
        fig
    )

    st.subheader(
        "Explained Variance"
    )

    st.bar_chart(
        model.explained_variance_ratio_
    )

# =====================
# SAVED MODEL
# =====================

with tab6:

    st.header(
        "Saved Model"
    )

    st.success(
        "Model Saved"
    )

    st.code(
        MODEL_FILE
    )

    st.write(
        os.path.exists(
            MODEL_FILE
        )
    )