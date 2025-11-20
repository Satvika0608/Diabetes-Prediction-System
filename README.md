# Diabetes Prediction Web App

A lightweight Flask web application that uses a pre-trained machine learning model to predict the likelihood of diabetes from common health measurements.

**Files of note**
- Flask app: `/mnt/data/app.py` :contentReference[oaicite:0]{index=0}  
- Trained model: `/mnt/data/trained_diabetes_prediction_model.pkl` :contentReference[oaicite:1]{index=1}

---

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoint](#api-endpoint)
- [Input Fields](#input-fields)
- [Model](#model)
- [Project Structure](#project-structure)
- [Extending the Project](#extending-the-project)
- [Troubleshooting](#troubleshooting)
- [License & Credits](#license--credits)

---

## Project Overview
This project is a demo web application that accepts user-provided health metrics and returns a diabetes prediction (Positive / Negative) along with class probabilities and a confidence percentage. The backend is implemented in Flask and relies on a serialized ML model (`trained_diabetes_prediction_model.pkl`) to make predictions. The main server code is in `app.py`. :contentReference[oaicite:2]{index=2} :contentReference[oaicite:3]{index=3}

---

## Features
- Simple and responsive Flask backend.
- Takes eight clinical inputs and returns:
  - Binary prediction (Positive / Negative)
  - Probability for each class
  - Confidence percentage for the predicted class
- JSON API response (easy to integrate with any frontend)
- Quick to run locally and straightforward to deploy

---

## Requirements
- Python 3.8+  
- Packages:
  - `flask`
  - `numpy`
  - `joblib`

Install with:
```bash
pip install flask numpy joblib
