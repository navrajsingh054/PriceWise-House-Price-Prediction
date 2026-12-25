
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path
from matplotlib.ticker import StrMethodFormatter

from what_if import (
    prepare_features,
    what_if_predict,
    plot_what_if
)

st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "price_model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


st.title("🏠 PriceWise")
st.subheader("California House Price Prediction")

st.write(
    "Estimate housing values and explore "
    "how different features affect predictions."
)

if not MODEL_PATH.is_file():
    st.error("Missing price_model.joblib file.")
    st.stop()

try:
    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns
    )

    with open(METADATA_PATH) as file:
        metadata = json.load(file)

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

ranges = metadata["ranges"]
examples = metadata["examples"]

labels = {
    "MedInc": "Median Income (in $10,000)",
    "HouseAge": "Median House Age (years)",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Household Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "BedroomRatio": "Bedroom-to-Room Ratio"
}

st.sidebar.title("Housing Details")

mode = st.sidebar.radio(
    "Choose mode",
    ["Predict House Price", "Compare Two Houses"]
)


# Collect housing inputs

def collect_inputs(house_name, key):

    with st.sidebar:

        st.subheader(house_name)

        preset = st.selectbox(
            "Starting example",
            list(examples.keys()),
            key=f"preset_{key}"
        )

        inputs = {}

        for feature in metadata["features"]:

            minimum = float(ranges[feature]["min"])
            maximum = float(ranges[feature]["max"])

            default = float(
                examples[preset]["inputs"][feature]
            )

            widget_key = f"{key}_{preset}_{feature}"

            if feature in ["HouseAge", "Population"]:

                inputs[feature] = st.slider(
                    labels[feature],
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=1.0,
                    format="%.0f",
                    key=widget_key
                )

            else:

                inputs[feature] = st.number_input(
                    labels[feature],
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    format="%.10f",
                    key=widget_key
                )

    return inputs, preset


# Validate inputs and predict

def predict_price(inputs, preset):

    if inputs["AveBedrms"] > inputs["AveRooms"]:

        st.warning(
            "Average bedrooms cannot exceed average rooms."
        )

        return None

    if any(inputs[f] <= 0 for f in [
        "AveRooms", "AveBedrms",
        "Population", "AveOccup"
    ]):

        st.warning("Housing inputs must be positive.")
        return None

    try:

        sample = prepare_features([inputs], model)

        price = float(
            model.predict(sample)[0] * 100000
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")
        return None

    st.metric(
        "Estimated Median House Value",
        f"${price:,.2f}"
    )

    if price < 0:
        st.warning("Unrealistic negative prediction.")

    if price > 500001:
        st.warning(
            "This prediction exceeds the approximate "
            "upper limit of the historical dataset."
        )

    unchanged = all(
        np.isclose(
            inputs[f],
            examples[preset]["inputs"][f],
            rtol=0,
            atol=1e-10
        )
        for f in inputs
    )

    if unchanged:

        expected = examples[preset]["expected_price"]

        if abs(price - expected) < 0.005:
            st.success("Prediction matches the notebook.")

        else:
            st.warning("Prediction differs from notebook.")

    with st.expander("View model input data"):
        st.dataframe(sample)

    return price


# Store predictions and current input combinations

houses = {}

if mode == "Predict House Price":

    inputs, preset = collect_inputs(
        "Your House", "single"
    )

    price = predict_price(inputs, preset)

    if price is not None:
        houses["Your House"] = (inputs, price)

else:

    inputs1, preset1 = collect_inputs("House A", "a")

    inputs2, preset2 = collect_inputs("House B", "b")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("House A")

        price1 = predict_price(inputs1, preset1)

        if price1 is not None:
            houses["House A"] = (inputs1, price1)

    with col2:

        st.subheader("House B")

        price2 = predict_price(inputs2, preset2)

        if price2 is not None:
            houses["House B"] = (inputs2, price2)

    if price1 is not None and price2 is not None:

        st.info(
            f"Price difference: "
            f"${abs(price1 - price2):,.2f}"
        )


# House price distribution

st.divider()

st.subheader("House Price Distribution")

fig, ax = plt.subplots(figsize=(9, 4))

ax.hist(
    np.array(metadata["house_prices"]) * 100000,
    bins=30,
    color="steelblue",
    edgecolor="white"
)

colors = ["red", "orange"]

for i, (name, (_, price)) in enumerate(houses.items()):

    ax.axvline(
        price,
        color=colors[i],
        linestyle="--",
        linewidth=2,
        label=f"{name}: ${price:,.0f}"
    )

ax.set_xlabel("Median House Value ($)")
ax.set_ylabel("Frequency")

ax.xaxis.set_major_formatter(
    StrMethodFormatter("${x:,.0f}")
)

if houses:
    ax.legend()

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


# What-If Explorer

st.divider()

st.header("📈 What-If Explorer")

st.write(
    "Change one feature while keeping the "
    "remaining housing inputs fixed."
)

if houses:

    selected_house = st.selectbox(
        "Explore house",
        list(houses.keys())
    )

    feature = st.selectbox(
        "Choose a feature to explore",
        metadata["features"],
        format_func=lambda x: labels[x]
    )

    current_inputs, current_price = houses[selected_house]

    results = what_if_predict(
        model,
        current_inputs,
        feature,
        ranges
    )

    fig = plot_what_if(
        results,
        labels[feature],
        current_inputs[feature],
        current_price
    )

    st.pyplot(fig)
    plt.close(fig)

    valid_results = results.dropna()

    if not valid_results.empty:

        first_price = valid_results[
            "Predicted Price"
        ].iloc[0]

        last_price = valid_results[
            "Predicted Price"
        ].iloc[-1]

        st.write(
            f"Across the valid range of {labels[feature]}, "
            f"the model's endpoint predictions are "
            f"${first_price:,.0f} and ${last_price:,.0f}."
        )

    st.caption(
        "This graph describes the model's behavior, "
        "not a causal relationship. Invalid housing "
        "combinations are excluded."
    )

else:

    st.warning(
        "Enter valid housing details to use the explorer."
    )


# California housing map

st.divider()

st.header("📍 California Housing Locations")

map_data = pd.DataFrame(metadata["map_points"])

st.map(map_data, zoom=5)

st.caption(
    f"Showing {len(map_data):,} sampled census block groups "
    "from the California Housing dataset."
)


# Feature importance and explanation

st.divider()

st.header("What Drives Price?")

feature_importance = pd.Series(
    metadata["feature_importance"]
).sort_values(ascending=False)

st.bar_chart(feature_importance)

st.caption(
    "Feature importance is from the Week 2 Random Forest model."
)

st.write("**Top three features:**")

descriptions = {
    "MedInc": "Household income can reflect purchasing power.",
    "HouseAge": "Housing age may reflect differences in local housing stock.",
    "AveRooms": "Average room count describes housing characteristics.",
    "AveBedrms": "Average bedroom count describes housing composition.",
    "Population": "Population describes neighborhood size.",
    "AveOccup": "Occupancy describes average household size.",
    "Latitude": "Latitude helps represent geographical location.",
    "Longitude": "Longitude helps represent geographical location.",
    "BedroomRatio": "The ratio describes the proportion of bedrooms."
}

for feature, score in feature_importance.head(3).items():

    st.write(
        f"- **{labels.get(feature, feature)}:** "
        f"{descriptions.get(feature, '')}"
    )

st.info(
    "The What-If Explorer shows how the selected model "
    "responds to changing features. Feature importance "
    "and model predictions do not establish causation."
)

st.divider()

st.caption(
    "Educational project based on 1990 California census data. "
    "Predictions represent historical neighborhood median "
    "house values, not current property valuations."
)
