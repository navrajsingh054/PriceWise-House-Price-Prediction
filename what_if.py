
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import StrMethodFormatter


def prepare_features(data, model):

    sample = pd.DataFrame(data).copy()

    if "BedroomRatio" in model.feature_names_in_:

        sample["BedroomRatio"] = (
            sample["AveBedrms"] / sample["AveRooms"]
        )

    return sample[list(model.feature_names_in_)]


def what_if_predict(model, current_inputs, feature, ranges):

    values = np.linspace(
        ranges[feature]["min"],
        ranges[feature]["max"],
        30
    )

    samples = pd.DataFrame(
        [current_inputs.copy() for _ in range(30)]
    )

    samples[feature] = values

    # Check for valid housing combinations
    valid = (
        (samples["AveBedrms"] <= samples["AveRooms"])
        & (samples["AveRooms"] > 0)
        & (samples["AveBedrms"] > 0)
        & (samples["AveOccup"] > 0)
        & (samples["Population"] > 0)
    )

    predictions = np.full(30, np.nan)

    if valid.any():

        model_inputs = prepare_features(
            samples.loc[valid], model
        )

        predictions[valid.to_numpy()] = (
            model.predict(model_inputs) * 100000
        )

    return pd.DataFrame({
        "Feature Value": values,
        "Predicted Price": predictions
    })


def plot_what_if(results, feature_label, current_value,
                 current_price):

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        results["Feature Value"],
        results["Predicted Price"],
        color="teal",
        linewidth=2.5,
        marker="o",
        markersize=3,
        label="Predicted price"
    )

    ax.axvline(
        current_value,
        color="orange",
        linestyle="--",
        label="Current feature value"
    )

    ax.scatter(
        current_value,
        current_price,
        color="orange",
        s=75,
        zorder=5
    )

    ax.set_title(f"What-If Analysis: {feature_label}")

    ax.set_xlabel(feature_label)
    ax.set_ylabel("Predicted House Value ($)")

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("${x:,.0f}")
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig
