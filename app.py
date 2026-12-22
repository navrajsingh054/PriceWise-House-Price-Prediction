
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path
from matplotlib.ticker import StrMethodFormatter

st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "price_model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

# Load saved model
@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

st.title("🏠 PriceWise")
st.subheader("California House Price Prediction")

st.write(
    "Enter housing details to estimate the median "
    "house value using a trained machine learning model."
)

# Check whether model file exists
if not MODEL_PATH.is_file():
    st.error(
        "Model file is missing. Please place "
        "price_model.joblib in the project folder."
    )
    st.stop()

# Load model safely
try:
    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns
    )
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

# Load training information
try:
    with open(METADATA_PATH) as file:
        metadata = json.load(file)
except Exception:
    st.error("metadata.json is missing or invalid.")
    st.stop()

ranges = metadata["ranges"]
examples = metadata["examples"]

# User-friendly input labels
labels = {
    "MedInc": "Median Income (in $10,000)",
    "HouseAge": "Median House Age (years)",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Household Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
}

# Application mode
mode = st.sidebar.radio(
    "Choose mode",
    ["Predict House Price", "Compare Two Houses"]
)

# Collect inputs and make prediction
def predict_house(house_name, key):

    st.subheader(house_name)

    preset = st.selectbox(
        "Select a starting example",
        list(examples.keys()),
        key=f"preset_{key}"
    )

    inputs = {}

    for feature in metadata["features"]:

        inputs[feature] = st.number_input(
            labels[feature],
            min_value=float(ranges[feature]["min"]),
            max_value=float(ranges[feature]["max"]),
            value=float(
                examples[preset]["inputs"][feature]
            ),
            format="%.10f",
            key=f"{key}_{preset}_{feature}"
        )

    # Input validation
    if inputs["AveBedrms"] > inputs["AveRooms"]:
        st.warning(
            "Average bedrooms cannot exceed average rooms."
        )
        return None

    if (
        inputs["AveRooms"] <= 0
        or inputs["AveBedrms"] <= 0
        or inputs["AveOccup"] <= 0
        or inputs["Population"] <= 0
    ):
        st.warning(
            "Rooms, bedrooms, occupancy and population "
            "must be positive."
        )
        return None

    sample = pd.DataFrame([inputs])

    # Recreate Week 2 engineered feature if needed
    if "BedroomRatio" in model.feature_names_in_:
        sample["BedroomRatio"] = (
            sample["AveBedrms"] / sample["AveRooms"]
        )

    # Match exact training feature order
    sample = sample[list(model.feature_names_in_)]

    try:
        prediction = model.predict(sample)[0]
        price = float(prediction * 100000)

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        return None

    # Display predicted price
    st.metric(
        "Estimated Median House Value",
        f"${price:,.2f}"
    )

    if price < 0:
        st.warning("The model produced an unrealistic negative estimate.")

    # Show notebook reference for unchanged input
    if all(
        inputs[feature] == examples[preset]["inputs"][feature]
        for feature in inputs
    ):
        expected = examples[preset]["expected_price"]

        if abs(price - expected) < 0.005:
            st.success("Prediction matches the notebook.")
        else:
            st.warning("Prediction differs from the notebook.")

    with st.expander("View model input data"):
        st.dataframe(sample)

    return price


# Single house mode
predictions = []

if mode == "Predict House Price":

    left, right = st.columns([1, 1])

    with left:
        price = predict_house("Housing Details", "single")

    if price is not None:
        predictions.append(("Estimated price", price))

    chart_area = right

# Compare two houses mode
else:

    col1, col2 = st.columns(2)

    with col1:
        price1 = predict_house("House A", "a")

    with col2:
        price2 = predict_house("House B", "b")

    if price1 is not None:
        predictions.append(("House A", price1))

    if price2 is not None:
        predictions.append(("House B", price2))

    if price1 is not None and price2 is not None:
        st.info(
            f"Difference in estimated value: "
            f"${abs(price1 - price2):,.2f}"
        )

    chart_area = st.container()


# House price distribution
with chart_area:

    st.subheader("House Price Distribution")

    prices = [
        value * 100000
        for value in metadata["house_prices"]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        prices,
        bins=30,
        color="steelblue",
        edgecolor="white",
        alpha=0.8
    )

    colors = ["red", "darkorange"]

    for index, (name, price) in enumerate(predictions):

        ax.axvline(
            price,
            color=colors[index],
            linestyle="--",
            linewidth=2.5,
            label=f"{name}: ${price:,.0f}"
        )

    ax.set_xlabel("Median House Value ($)")
    ax.set_ylabel("Frequency")

    ax.xaxis.set_major_formatter(
        StrMethodFormatter("${x:,.0f}")
    )

    if predictions:
        ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "These estimates are based on historical California "
    "housing data from 1990. They represent neighborhood "
    "median values, not current individual property valuations."
)
