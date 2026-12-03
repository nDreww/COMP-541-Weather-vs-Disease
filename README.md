# Weather and Disease Prediction App

This is a small Streamlit app for Mahin's COMP-541 class project. It uses the supplied `WeatherDisease.csv` and the same weather-only Random Forest setup as the completed notebook.

## Run it on macOS or Linux

1. Unzip the project and open a terminal in the `WeatherDiseaseApp` folder.
2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the requirements and start the app:

   ```bash
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

## Run it on Windows

Open Command Prompt or PowerShell in the `WeatherDiseaseApp` folder, then run:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the app in your browser. Keep `WeatherDisease.csv` in the same folder as `app.py`.

## What the app does

- Accepts temperature, humidity, and wind speed inputs.
- Predicts one of the dataset's 11 `prognosis` labels with a Random Forest classifier.
- Shows the cleaned-data label counts and average weather measurements.
- Displays the model's holdout accuracy and macro-F1 score.

The app trains the model from the included CSV on startup and caches it during the session. It uses a stratified 80/20 split and a fixed random seed, matching the notebook's setup.

## Important limitation

The model reached about 36.7% holdout accuracy and 0.246 macro-F1 in the project. It is a classroom demonstration, not a diagnosis or treatment tool. The uploaded files do not document the dataset's source or collection method. The model's output should not guide medical decisions.
