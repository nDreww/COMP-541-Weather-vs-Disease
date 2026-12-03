from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Mahin: Set the application title and use a wide layout for charts and controls.
st.set_page_config(page_title="Weather and Disease Project", page_icon="🌦️", layout="wide")

# Mahin: Keep the dataset path beside this app so the project works after unzipping.
DATA_PATH = Path(__file__).resolve().parent / "WeatherDisease.csv"

# Mahin: Name the label and the three weather inputs used by the notebook model.
TARGET = "prognosis"
WEATHER_FEATURES = ["Temperature (C)", "Humidity", "Wind Speed (km/h)"]


# Mahin: Read and clean the supplied data once, then reuse it as the app reruns.
@st.cache_data
def load_data(csv_path: str, file_modified: float) -> pd.DataFrame:
    """Load the CSV and apply the same duplicate and missing-row cleanup as the notebook."""
    del file_modified  # Mahin: Use this value as a cache key when the CSV changes.
    data = pd.read_csv(csv_path)
    data = data.drop_duplicates().dropna().copy()
    return data


# Mahin: Train the demo model once and cache it so sliders do not retrain it.
@st.cache_resource
def train_demo_model(csv_path: str, file_modified: float):
    """Train and evaluate the same weather-only random forest used in the project."""
    data = load_data(csv_path, file_modified)
    features = data[WEATHER_FEATURES]
    labels = data[TARGET]

    # Mahin: Preserve the notebook's stratified 80/20 split and fixed random seed.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    # Mahin: Match the random-forest settings used in the completed notebook.
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    model.fit(x_train, y_train)

    # Mahin: Calculate holdout metrics to show users the model's measured performance.
    test_predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "macro_f1": f1_score(y_test, test_predictions, average="macro", zero_division=0),
        "records": len(data),
        "labels": int(labels.nunique()),
    }
    return model, data, metrics


# Mahin: Show a clear error if the CSV was not kept beside app.py.
if not DATA_PATH.exists():
    st.error("WeatherDisease.csv is missing. Keep it in the same folder as app.py.")
    st.stop()

# Mahin: Pass the file's modified time into the cache so replacing the CSV refreshes results.
file_version = DATA_PATH.stat().st_mtime

# Mahin: Load the cleaned data and the trained model for the three application tabs.
data = load_data(str(DATA_PATH), file_version)
model, data, model_metrics = train_demo_model(str(DATA_PATH), file_version)

# Mahin: Introduce the project and explain the meaning and limits of a model output.
st.title("Weather and Disease Prediction")
st.caption("COMP-541 class project by Mahin")
st.warning(
    "Class-project demonstration only. The model predicts a label from this dataset. "
    "It is not a diagnosis tool and should not guide medical decisions."
)

# Mahin: Separate prediction, data exploration, and project explanation into tabs.
predict_tab, data_tab, about_tab = st.tabs(["Try a prediction", "Explore the data", "Project and model"])

with predict_tab:
    # Mahin: Explain that the model accepts only the three weather measurements.
    st.subheader("Enter weather conditions")
    st.write("The sliders use the ranges found in the supplied dataset.")

    # Mahin: Set each widget's bounds and default from the cleaned dataset.
    temperature_min = round(float(data["Temperature (C)"].min()), 1)
    temperature_max = round(float(data["Temperature (C)"].max()), 1)
    humidity_min_percent = round(float(data["Humidity"].min() * 100), 1)
    humidity_max_percent = round(float(data["Humidity"].max() * 100), 1)
    wind_min = round(float(data["Wind Speed (km/h)"].min()), 1)
    wind_max = round(float(data["Wind Speed (km/h)"].max()), 1)

    # Mahin: Place the input sliders side by side for a simple application workflow.
    temperature_col, humidity_col, wind_col = st.columns(3)
    with temperature_col:
        temperature = st.slider(
            "Temperature (°C)",
            min_value=temperature_min,
            max_value=temperature_max,
            value=round(float(data["Temperature (C)"].mean()), 1),
            step=0.1,
        )
    with humidity_col:
        humidity_percent = st.slider(
            "Humidity (%)",
            min_value=humidity_min_percent,
            max_value=humidity_max_percent,
            value=round(float(data["Humidity"].mean() * 100), 1),
            step=0.1,
        )
    with wind_col:
        wind_speed = st.slider(
            "Wind speed (km/h)",
            min_value=wind_min,
            max_value=wind_max,
            value=round(float(data["Wind Speed (km/h)"].mean()), 1),
            step=0.1,
        )

    # Mahin: Convert the UI values into the exact feature columns and units the model expects.
    input_row = pd.DataFrame(
        [{
            "Temperature (C)": temperature,
            "Humidity": humidity_percent / 100,
            "Wind Speed (km/h)": wind_speed,
        }],
        columns=WEATHER_FEATURES,
    )

    # Mahin: Run the prediction only when the user selects the button.
    if st.button("Predict dataset label", type="primary"):
        predicted_label = model.predict(input_row)[0]
        st.success(f"Model output: **{predicted_label}**")
        st.caption("This is a dataset-label prediction, not a medical diagnosis.")

with data_tab:
    # Mahin: Summarize the cleaned data so users can see what the app analyzes.
    st.subheader("Dataset overview")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Records after cleaning", f"{model_metrics['records']:,}")
    metric_b.metric("Disease labels", str(model_metrics["labels"]))
    metric_c.metric("Missing values", f"{int(data.isna().sum().sum()):,}")

    # Mahin: Plot the disease-label counts and show average weather by label.
    st.markdown("#### Number of records by dataset label")
    label_counts = data[TARGET].value_counts().rename("Records").sort_values(ascending=False)
    st.bar_chart(label_counts)

    st.markdown("#### Average weather measurements by label")
    weather_means = data.groupby(TARGET)[WEATHER_FEATURES].mean().round(2)
    st.dataframe(weather_means, use_container_width=True)

with about_tab:
    # Mahin: Present the mining methods and holdout scores from the completed project.
    st.subheader("Data-mining concepts used")
    st.markdown(
        """
        - **Data preparation:** removed exact duplicate rows and checked missing values.
        - **Exploratory analysis:** summarized labels and compared weather distributions.
        - **Statistical association:** used Kruskal–Wallis tests and effect sizes.
        - **Association rules:** summarized weather-bin patterns with support, confidence, and lift.
        - **Classification:** compared a majority baseline, logistic regression, and random forest.
        - **Clustering:** grouped standardized weather values with K-means and viewed them with PCA.
        """
    )

    # Mahin: Report current holdout metrics for the random forest used by the app.
    score_a, score_b = st.columns(2)
    score_a.metric("Holdout accuracy", f"{model_metrics['accuracy']:.1%}")
    score_b.metric("Holdout macro-F1", f"{model_metrics['macro_f1']:.3f}")

    # Mahin: Add the cross-validation context and the dataset-source limitation.
    st.info(
        "In the notebook, five-fold cross-validation gave about 36.1% accuracy and "
        "0.245 macro-F1. Weather alone is a weak predictor across 11 labels."
    )
    st.write(
        "The uploaded files do not document the dataset's source or collection method. "
        "The results describe this file only and do not establish causation."
    )
