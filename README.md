# Weather Prediction

A machine learning project that predicts weather conditions from historical meteorological data. The repository contains the datasets, the Python scripts used to load, process and model the data, and a test script for checking the results.

---

## Table of Contents

1. [Overview](#overview)
2. [Objectives](#objectives)
3. [Repository Structure](#repository-structure)
4. [Dataset Description](#dataset-description)
5. [Technologies Used](#technologies-used)
6. [System Requirements](#system-requirements)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Methodology](#methodology)
10. [Model Evaluation](#model-evaluation)
11. [Results](#results)
12. [Applications](#applications)
13. [Limitations](#limitations)
14. [Future Scope](#future-scope)
15. [Troubleshooting](#troubleshooting)
16. [Contributing](#contributing)
17. [License](#license)
18. [Author](#author)

---

## Overview

Weather forecasting is important for agriculture, transport, energy planning, event management and everyday decision making. This project applies machine learning to historical weather observations in order to learn the relationship between measured weather variables (such as temperature, humidity, pressure, wind and sunshine) and the weather outcome that follows.

The repository includes a full dataset, a lighter version of the dataset for faster experiments, and a labels file that marks whether the weather on a given day was suitable for a picnic. The labels file makes it possible to treat the problem as a classification task as well as a numerical prediction task.

---

## Objectives

- Load and understand a multi-year weather dataset.
- Clean and prepare the data for machine learning.
- Train a model that predicts weather conditions from past observations.
- Use a binary picnic label as a practical, easy-to-interpret prediction target.
- Evaluate the model on unseen data using standard metrics.
- Provide a simple test script to verify the pipeline end to end.

---

## Repository Structure

```
Weather-Prediction/
|
|-- wether predictor/                       Folder containing the predictor module
|-- wether.py                               Main script: data loading, preprocessing, model training
|-- w_test.py                               Test script for checking predictions and the pipeline
|-- requirements.txt                        List of Python dependencies
|-- weather_prediction_dataset.csv          Full weather dataset
|-- weather_prediction_dataset_light.csv    Reduced dataset for quick experiments
|-- weather_prediction_picnic_labels.csv    Binary labels for picnic-suitable weather
|-- LICENSE                                 CC0 1.0 Universal license
|-- README.md                               Project documentation
```

### File Descriptions

| File / Folder | Purpose |
|---|---|
| `wether.py` | Main program. Reads the dataset, prepares features, trains the model and produces predictions. |
| `w_test.py` | Test script used to check the trained model or the pipeline on sample or held-out data. |
| `wether predictor/` | Folder containing additional predictor code and supporting files. |
| `weather_prediction_dataset.csv` | Complete dataset of daily weather observations. |
| `weather_prediction_dataset_light.csv` | Smaller version of the dataset, useful for debugging and fast training. |
| `weather_prediction_picnic_labels.csv` | Target labels (picnic weather or not) aligned with the dataset rows. |
| `requirements.txt` | Libraries required to run the project. |
| `LICENSE` | Creative Commons CC0 1.0 Universal license. |

> Note: the folder name `wether predictor` contains a space and is spelled as it appears in the repository. Wrap the path in quotes when using it in a terminal, for example `cd "wether predictor"`.

---

## Dataset Description

The dataset consists of daily weather observations recorded over several years for multiple locations. Each row represents one day, and the columns hold measurements for each location.

**Typical variables in the data**

| Variable | Description |
|---|---|
| Cloud cover | Fraction of the sky covered by cloud |
| Humidity | Relative humidity of the air |
| Pressure | Atmospheric pressure |
| Global radiation | Solar radiation reaching the ground |
| Precipitation | Amount of rainfall or snowfall |
| Sunshine | Hours of sunshine |
| Mean, minimum and maximum temperature | Daily temperature statistics |

**Dataset variants**

- `weather_prediction_dataset.csv`: the complete dataset, used for final training and evaluation.
- `weather_prediction_dataset_light.csv`: a reduced version for quick tests and development.
- `weather_prediction_picnic_labels.csv`: a labels file where each day is marked as suitable (1) or not suitable (0) for a picnic.

> Update this section with the exact number of rows, columns, locations and the date range once you confirm them from the CSV files. You can print them with:
> ```python
> import pandas as pd
> df = pd.read_csv("weather_prediction_dataset.csv")
> print(df.shape)
> print(df.columns.tolist())
> print(df.head())
> ```

---

## Technologies Used

| Category | Technology |
|---|---|
| Programming language | Python 3 |
| Data handling | Pandas, NumPy |
| Machine learning | Scikit-learn (or the framework listed in `requirements.txt`) |
| Visualisation | Matplotlib, Seaborn |
| Version control | Git and GitHub |

The exact libraries and versions are listed in `requirements.txt`.

---

## System Requirements

- Python 3.8 or later
- pip (Python package manager)
- At least 4 GB of RAM recommended
- Any operating system: Windows, macOS or Linux

---

## Installation

**Step 1: Clone the repository**

```bash
git clone https://github.com/Yagy190/Weather-Prediction.git
cd Weather-Prediction
```

**Step 2: Create a virtual environment (recommended)**

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**Step 3: Install the dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Verify the installation**

```bash
python -c "import pandas, numpy; print('Setup successful')"
```

---

## Usage

### Run the main script

```bash
python wether.py
```

This loads the dataset, prepares the data, trains the model and prints the evaluation results.

### Run the test script

```bash
python w_test.py
```

This checks the pipeline and prints the predictions or test metrics.

### Use the light dataset for faster runs

If training is slow, point the script to the smaller file by changing the dataset path in the code:

```python
df = pd.read_csv("weather_prediction_dataset_light.csv")
```

### Make a prediction in your own code

```python
import pandas as pd

data = pd.read_csv("weather_prediction_dataset.csv")
labels = pd.read_csv("weather_prediction_picnic_labels.csv")

# Split features and target, then train and predict using the steps in wether.py
```

---

## Methodology

The project follows a standard machine learning workflow.

**1. Data loading**
The weather CSV file and the picnic labels file are read into Pandas DataFrames.

**2. Data cleaning**
Missing values are handled, duplicate rows are removed, and columns that are not useful for prediction (such as date identifiers) are dropped or converted.

**3. Feature preparation**
Numerical features are selected and scaled so that variables with large ranges (for example pressure) do not dominate variables with small ranges (for example cloud cover).

**4. Train and test split**
The data is divided into a training set and a test set so the model is evaluated on data it has not seen. Because weather is time-ordered data, a chronological split (training on earlier years, testing on later years) gives a more honest estimate than a random split.

**5. Model training**
The model learns the relationship between the weather features and the target.

**6. Prediction and testing**
The trained model predicts on the test set, and `w_test.py` can be used to check the results.

**7. Evaluation**
Predictions are compared with the real values using suitable metrics (see the next section).

### Pipeline Diagram

```
  CSV Dataset  --->  Cleaning  --->  Feature Scaling  --->  Train/Test Split
                                                                  |
                                                                  v
       Evaluation  <---  Prediction on Test Data  <---  Model Training
```

---

## Model Evaluation

The metrics used depend on the type of target.

**For classification (picnic label)**

| Metric | Meaning |
|---|---|
| Accuracy | Percentage of correct predictions |
| Precision | Of all days predicted as suitable, how many truly were |
| Recall | Of all truly suitable days, how many were found |
| F1-score | Balance between precision and recall |
| Confusion matrix | Counts of correct and incorrect predictions per class |

**For numerical prediction (such as temperature)**

| Metric | Meaning |
|---|---|
| MAE | Mean absolute error |
| MSE / RMSE | Squared error and its square root, which penalise large errors |
| R-squared | How much of the variation the model explains |

---

## Results

Add your final results here after running the project.

| Model | Accuracy / R-squared | Notes |
|---|---|---|
| Model used in `wether.py` | (add value) | (add notes) |

You can also add plots, for example a confusion matrix or a predicted-versus-actual temperature chart, by saving them with `plt.savefig("results.png")` and embedding them:

```markdown
![Results](results.png)
```

---

## Applications

- Short-term local weather forecasting
- Agricultural planning such as irrigation and sowing
- Travel and logistics scheduling
- Outdoor event and picnic planning
- Energy demand and solar power estimation
- Educational use for learning time-series and classification techniques

---

## Limitations

- Predictions depend entirely on the quality and coverage of the historical data.
- The dataset covers a limited period and set of locations, so the model may not generalise to other regions or to climate change trends.
- Weather is a chaotic system, so accuracy drops as the forecast horizon increases.
- A simple model cannot match physics-based numerical weather prediction systems.

---

## Future Scope

- Compare several algorithms (Logistic Regression, Random Forest, Gradient Boosting, Neural Networks).
- Add time-series models such as ARIMA, LSTM or GRU for multi-day forecasting.
- Tune hyperparameters with cross-validation.
- Connect to a live weather API for real-time predictions.
- Build a web interface using Flask or Streamlit.
- Add more visualisations and a model comparison dashboard.
- Deploy the application to a cloud platform.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your virtual environment. |
| `FileNotFoundError` for a CSV | Run the script from the repository root so relative paths resolve correctly. |
| Path error with `wether predictor` | Put the folder name in quotes because it contains a space. |
| Training is very slow | Switch to `weather_prediction_dataset_light.csv`. |
| Version conflicts | Use a fresh virtual environment with Python 3.8 or later. |

---

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a new branch: `git checkout -b feature/your-feature`
3. Make your changes and commit: `git commit -m "Add your feature"`
4. Push the branch: `git push origin feature/your-feature`
5. Open a pull request describing your changes.

---

## License

This project is released under the Creative Commons CC0 1.0 Universal license. You are free to copy, modify, distribute and use the work, including for commercial purposes, without asking permission. See the `LICENSE` file for the full text.

---

## Author

Yagy
GitHub: [Yagy190](https://github.com/Yagy190)
