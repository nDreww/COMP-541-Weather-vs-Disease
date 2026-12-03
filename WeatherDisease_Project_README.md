# Weather and Disease Prediction — COMP-541
# Project authors: Mahin, Paola, Andrew
## Project question

How are temperature, humidity, and wind speed associated with the disease labels in the supplied dataset, and how well can weather alone predict those labels?

## Project files

- `WeatherDiseasePrediction_mahin.ipynb` — complete, executed analysis notebook with explanatory `# Mahin:` comments throughout the code.
- `WeatherDisease.csv` — supplied dataset used by the notebook.

Keep the notebook and CSV in the same folder. Run the notebook from top to bottom in Jupyter or another compatible notebook environment.

## Author notes

Code comments are prefixed with `# Mahin:` and explain the purpose of each analysis operation.

## Dataset

The supplied CSV has 5,200 rows and 50 columns before cleaning. It includes age, gender, three weather variables, symptom/health-history indicators, and the `prognosis` label. Exact duplicate rows are removed. The analysis uses 4,981 rows after dropping 219 duplicates; no rows contain missing values. The label has 11 categories.

The uploaded files do not identify the dataset's source, collection period, location, or label-generation process. Add the source citation and data provenance if they are available from the course materials before submitting.

## Methods

1. Data-quality checks and disease-label distribution.
2. Weather summaries and boxplots across disease labels.
3. Kruskal–Wallis tests with Bonferroni adjustment and epsilon-squared effect sizes.
4. Weather-quartile association rules summarized with support, confidence, and lift.
5. Weather-only classification compared with a most-frequent baseline and logistic regression; evaluation uses a stratified 80/20 holdout split and five-fold stratified cross-validation.
6. Exploratory K-means clustering on standardized weather variables, followed by a comparison of cluster composition with disease labels.

## Main results

- Temperature has the clearest association with the labels (Kruskal–Wallis p < 0.001; epsilon-squared ≈ 0.128).
- Humidity has a small association (Bonferroni-adjusted p ≈ 0.004; epsilon-squared ≈ 0.004).
- Wind speed is not statistically significant after adjustment (adjusted p ≈ 0.868).
- The weather-only random forest reaches about 36% holdout accuracy and 0.246 macro-F1, versus about 19% accuracy for the majority-label baseline. Five-fold cross-validation gives about 36% accuracy and 0.245 macro-F1 for the random forest.

These results suggest that weather alone is a weak predictor of the 11 labels. They describe patterns in this dataset only.

## Limitations

The analysis is observational, the dataset provenance is undocumented in the supplied files, and no external validation data are available. Association does not show causation. The notebook is an academic data-analysis exercise and must not be used for diagnosis or medical decisions.

## Software

Python 3.10 or newer with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, and `scikit-learn`.
