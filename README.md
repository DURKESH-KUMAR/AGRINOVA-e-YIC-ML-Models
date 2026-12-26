# AGRINOVA ML Models (e-YIC)

> Desktop tools that train and compare onion-spoilage prediction models from storage sensor data.

These are the machine-learning tools behind AGRINOVA, developed for e-YIC. They learn from temperature, humidity and gas readings to forecast spoilage under different ventilation conditions. A separate surrogate-model tool helps optimise the air nozzle design from CFD results.

## Features

- Random Forest and Gradient Boosting regressors (scikit-learn)
- Tkinter apps: choose a CSV, run the pipeline, then view metrics, forecast and plots
- Every training session is saved to a pickle file and listed in a history tab
- Accuracy viewer with metrics, confusion matrices, scatter plots and model ranking
- Nozzle surrogate model covering velocity, flow uniformity, pressure drop and volume flow

## Input data

The spoilage apps expect a CSV like this:
```csv
Timestamp,Temp,Hum,Gas
01-03-2026 10:00,28.5,65.2,120
```

## Files

- `Model ML 1/`, `Model ML 2/`, `Model ML 3/` - the training app configured for three model sets, each with sample data
- `Accuracy/Agrinova.py` - compares the three saved models
- `Surrogate model/test.py` - nozzle optimisation app
- `Surrogate model/final_analysis_data.csv` - CFD data for the surrogate model
- `RF & GB/` - ready-built executables, trained models and the exhaust, blower and no-ventilation datasets

## Getting started

```bash
git clone https://github.com/DURKESH-KUMAR/AGRINOVA-e-YIC-ML-Models.git
cd AGRINOVA-e-YIC-ML-Models
```

```bash
pip install numpy pandas matplotlib scikit-learn seaborn
cd "Model ML 1"
python agrinova_app.py
```
Pick `sample_onion_data.csv`, name the session and click **Run Pipeline**.

> Pickle files can run code when loaded. Only open `.pkl` files you trust.

## License

Released under the MIT License.

## Author

**Durkesh Kumar S** - [GitHub](https://github.com/DURKESH-KUMAR) | [LinkedIn](https://www.linkedin.com/in/durkeshkumar)
