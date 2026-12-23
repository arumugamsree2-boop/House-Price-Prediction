
import streamlit as st
import numpy as np
import pandas as pd
import joblib

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="AI House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

USD_TO_INR = 92.85

st.title("🏠 AI House Price Prediction")
st.write("Predict house prices using house details or house images.")

st.info("Predictions are approximate AI-based estimates.")

# -------------------------------
# LOAD MODELS
# -------------------------------

@st.cache_resource
def load_models():

    tabular_model = joblib.load(
        "/content/house_price_model.pkl"
    )

    image_model = joblib.load(
        "/content/image_price_model.pkl"
    )

    feature_model = load_model(
        "/content/mobilenet_feature_extractor.keras"
    )

    return tabular_model, image_model, feature_model


try:
    tabular_model, image_model, feature_model = load_models()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# -------------------------------
# CURRENCY CONVERSION
# -------------------------------

def convert_to_inr(usd_price):
    return float(usd_price) * USD_TO_INR


def show_price(prediction):

    inr_price = convert_to_inr(prediction)

    st.success(
        f"Estimated House Price: ₹{inr_price:,.2f}"
    )

    st.caption(
        f"Original model prediction: ${float(prediction):,.2f}"
    )


# -------------------------------
# TABS
# -------------------------------

tab1, tab2 = st.tabs([
    "🏡 House Details Prediction",
    "📸 House Image Prediction"
])


# =================================
# TAB 1: HOUSE DETAILS
# =================================

with tab1:

    st.subheader("Enter House Details")

    numeric_columns = [
        "Id",
        "Area",
        "Bedrooms",
        "Bathrooms",
        "Floors",
        "YearBuilt"
    ]

    categorical_columns = [
        "Location",
        "Condition",
        "Garage"
    ]

    preprocessing = tabular_model.named_steps["preprocessing"]

    num_pipeline = preprocessing.named_transformers_["num"]
    cat_pipeline = preprocessing.named_transformers_["cat"]

    numeric_defaults = (
        num_pipeline.named_steps["imputer"].statistics_
    )

    encoder = cat_pipeline.named_steps["encoder"]
    category_values = encoder.categories_

    values = {}

    st.markdown("### Numeric Details")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(numeric_columns):

        default_value = float(numeric_defaults[i])

        with (col1 if i % 2 == 0 else col2):

            values[feature] = st.number_input(
                feature,
                value=default_value,
                format="%.2f",
                key=f"numeric_{feature}"
            )

    st.markdown("### Category Details")

    col3, col4 = st.columns(2)

    for i, feature in enumerate(categorical_columns):

        options = [
            str(value) for value in category_values[i]
        ]

        with (col3 if i % 2 == 0 else col4):

            values[feature] = st.selectbox(
                feature,
                options=options,
                key=f"category_{feature}"
            )

    if st.button(
        "Predict House Price",
        type="primary",
        key="details_predict"
    ):

        try:

            input_df = pd.DataFrame(
                [values],
                columns=list(tabular_model.feature_names_in_)
            )

            prediction = tabular_model.predict(input_df)[0]

            show_price(prediction)

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =================================
# TAB 2: HOUSE IMAGE
# =================================

with tab2:

    st.subheader("Upload House Image")

    uploaded_image = st.file_uploader(
        "Choose a house image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        image = Image.open(
            uploaded_image
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded House Image",
            use_container_width=True
        )

        if st.button(
            "Predict Price From Image",
            type="primary",
            key="image_predict"
        ):

            try:

                with st.spinner("Analyzing house image..."):

                    resized_image = image.resize((160, 160))

                    image_array = img_to_array(resized_image)

                    image_array = preprocess_input(image_array)

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    features = feature_model.predict(
                        image_array,
                        verbose=0
                    )

                    prediction = image_model.predict(
                        features
                    )[0]

                show_price(prediction)

            except Exception as e:

                st.error(f"Image prediction error: {e}")


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "AI-Based House Price Prediction | Currency: INR"
)

st.caption(
    "Note: Currency conversion uses an approximate "
    "USD to INR rate. Model estimates are not official valuations."
)
