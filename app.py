# app.py
from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load the pre-trained model
model = joblib.load('trained_diabetes_prediction_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = {
            'Pregnancies': float(request.form['pregnancies']),
            'Glucose': float(request.form['glucose']),
            'BloodPressure': float(request.form['blood_pressure']),
            'SkinThickness': float(request.form['skin_thickness']),
            'Insulin': float(request.form['insulin']),
            'BMI': float(request.form['bmi']),
            'DiabetesPedigreeFunction': float(request.form['pedigree']),
            'Age': float(request.form['age'])
        }
        
        # Convert to numpy array for prediction
        features = np.array([[
            data['Pregnancies'],
            data['Glucose'],
            data['BloodPressure'],
            data['SkinThickness'],
            data['Insulin'],
            data['BMI'],
            data['DiabetesPedigreeFunction'],
            data['Age']
        ]])
        
        # Make prediction
        prediction = model.predict(features)
        probability = model.predict_proba(features)[0]
        
        # Format results
        result = "Positive" if prediction[0] == 1 else "Negative"
        confidence = round(probability[prediction[0]] * 100, 1)
        
        return jsonify({
            'prediction': result,
            'confidence': confidence,
            'probability_negative': round(probability[0]*100, 1),
            'probability_positive': round(probability[1]*100, 1)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)