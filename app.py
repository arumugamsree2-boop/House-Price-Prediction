
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

# ---------------------------------
# BASE DIRECTORY
# ---------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------
# MODERN UI DESIGN
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #eef5ff,
        #f8fbff,
        #e5efff
    );
}

.main .block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #123567 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #183b68 !important;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #dbeafe;
    box-shadow: 0 4px 15px rgba(30,64,175,0.07);
}

.stButton > button {
    background: linear-gradient(90deg,#174ea6,#2878d0);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #123567;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #8bb8ed;
    border-radius: 16px;
    padding: 20px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: white;
    padding: 10px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# CURRENCY CONVERSION
# ---------------------------------

USD_TO_INR = 92.85  # Approximate conversion assumption


def show_price(prediction):

    inr_price = float(prediction) * USD_TO_INR

    st.success(
        f"🏡 Estimated House Price: ₹{inr_price:,.2f}"
    )

    st.caption(
        f"Original model prediction: ${float(prediction):,.2f}"
    )

    st.info(
        "This is an approximate AI-based estimate, "
        "not an official property valuation."
    )


# ---------------------------------
# LOAD MODELS
# ---------------------------------

@st.cache_resource
def load_models():

    tabular_model = joblib.load(
        os.path.join(BASE_DIR, "house_price_model.pkl")
    )

    image_model = joblib.load(
        os.path.join(BASE_DIR, "image_price_model.pkl")
    )

    feature_model = load_model(
        os.path.join(BASE_DIR, "mobilenet_feature_extractor.keras"),
        compile=False
    )

    return tabular_model, image_model, feature_model


# ---------------------------------
# MODEL LOADING
# ---------------------------------

try:

    tabular_model, image_model, feature_model = load_models()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------------------------
# HEADER
# ---------------------------------

st.title("🏡 AI House Price Prediction")

st.write(
    "Predict house prices using house details "
    "or house images."
)

st.info(
    "Predictions are approximate AI-based estimates."
)


# ---------------------------------
# TABS
# ---------------------------------

tab1, tab2 = st.tabs([
    "🏠 House Details Prediction",
    "📸 House Image Prediction"
])


# =================================
# TAB 1: HOUSE DETAILS
# =================================

with tab1:

    st.subheader("Enter House Details")

    st.write(
        "Provide the property information "
        "to estimate its price."
    )

    preprocessing = tabular_model.named_steps["preprocessing"]

    num_pipeline = preprocessing.named_transformers_["num"]

    cat_pipeline = preprocessing.named_transformers_["cat"]

    numeric_defaults = (
        num_pipeline.named_steps["imputer"].statistics_
    )

    encoder = cat_pipeline.named_steps["encoder"]

    category_values = encoder.categories_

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

    values = {}

    col1, col2 = st.columns(2)

    # Numeric inputs

    with col1:

        st.markdown("### 📐 Property Information")

        for i, column in enumerate(numeric_columns):

            default_value = float(numeric_defaults[i])

            if column == "Id":

                values[column] = st.number_input(
                    "House ID",
                    min_value=0,
                    value=max(0, int(default_value)),
                    step=1
                )

            elif column == "Area":

                values[column] = st.number_input(
                    "Area (sq. ft.)",
                    min_value=1.0,
                    value=max(1.0, default_value)
                )

            elif column == "YearBuilt":

                values[column] = st.number_input(
                    "Year Built",
                    min_value=1800,
                    max_value=2100,
                    value=min(2100, max(1800, int(default_value)))
                )

            else:

                values[column] = st.number_input(
                    column,
                    min_value=0,
                    value=max(0, int(default_value)),
                    step=1
                )

    # Categorical inputs

    with col2:

        st.markdown("### 🏡 Additional Details")

        for i, column in enumerate(categorical_columns):

            options = [
                str(value) for value in category_values[i]
            ]

            values[column] = st.selectbox(
                column,
                options
            )

    st.markdown("---")

    if st.button("🔍 Predict House Price", key="details_predict"):

        try:

            input_df = pd.DataFrame(
                [values],
                columns=list(tabular_model.feature_names_in_)
            )

            prediction = tabular_model.predict(input_df)[0]

            st.markdown("### Prediction Result")

            show_price(prediction)

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =================================
# TAB 2: HOUSE IMAGE
# =================================

with tab2:

    st.subheader("Upload House Image")

    st.write(
        "Upload a house photograph to estimate "
        "its price using the image prediction model."
    )

    uploaded_file = st.file_uploader(
        "Choose a house image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded House Image",
                use_container_width=True
            )

            if st.button(
                "📸 Predict From Image",
                key="image_predict"
            ):

                resized_image = image.resize((160, 160))

                image_array = np.array(resized_image)

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                image_array = preprocess_input(
                    image_array.astype("float32")
                )

                features = feature_model.predict(
                    image_array,
                    verbose=0
                )

                prediction = image_model.predict(
                    features
                )[0]

                st.markdown("### Image Prediction Result")

                show_price(prediction)

        except Exception as e:

            st.error(f"Image prediction error: {e}")


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#55708f;">
        <h4>🏡 AI House Price Prediction</h4>
        <p>Powered by Machine Learning and Deep Learning</p>
        <p>House Details + Image Based Price Estimation</p>
    </div>
    """,
    unsafe_allow_html=True
)
