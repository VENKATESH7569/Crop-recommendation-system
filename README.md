# Crop Recommendation System

A Flask application that recommends one of 22 crop classes from soil nutrients and environmental measurements.

## Inputs and prediction

The application accepts nitrogen, phosphorus, potassium, temperature, humidity, pH, and rainfall. It applies saved MinMax and StandardScaler transformations before calling the trained model.

## Run locally

The application currently lives in [Downloads/Crop-recommendation-system-master](Downloads/Crop-recommendation-system-master).

```bash
git clone https://github.com/VENKATESH7569/Crop-recommendation-system.git
cd Crop-recommendation-system/Downloads/Crop-recommendation-system-master
python -m venv .venv
```

Activate the new environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [localhost:5000](http://localhost:5000). Use a fresh environment rather than the legacy `venv/` directory committed with the original project.

## Repository guide

The application directory contains `app.py`, the modeling notebook, three saved model/scaler artifacts, `requirements.txt`, and HTML templates.

## Limitations

Recommendations are outputs of the trained model, not field-validated agricultural advice. Input units and ranges must match the training dataset. Saved model artifacts may require compatible scikit-learn versions.
