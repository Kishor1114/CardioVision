# ================================
# app.py
# ================================
from flask import Flask, render_template, request
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Initialize Flask app
app = Flask(__name__)

# Load models
rf_model = pickle.load(open('models/model_randomforest.pkl', 'rb'))
lr_model = pickle.load(open('models/model_logistic.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user inputs from form
        height = float(request.form['height'])
        weight = float(request.form['weight'])
        ap_lo = float(request.form['ap_lo'])
        ap_hi = float(request.form['ap_hi'])
        cholesterol = int(request.form['cholesterol'])
        gluc = int(request.form['gluc'])
        smoke = int(request.form['smoke'])
        alco = int(request.form['alco'])
        active = int(request.form['active'])
        age = int(request.form['age']) * 365  # convert to days

        # Create array for prediction
        features = np.array([[height, weight, ap_lo, ap_hi,
                              cholesterol, gluc, smoke, alco,
                              active, age]])

        # Predictions
        rf_pred = rf_model.predict(features)[0]
        lr_pred = lr_model.predict(features)[0]

        rf_prob = rf_model.predict_proba(features)[0][1]
        lr_prob = lr_model.predict_proba(features)[0][1]

        # Example accuracies (could calculate dynamically)
        rf_acc = 87.23
        lr_acc = 81.45

        # Plot accuracy comparison
        models = ['Random Forest', 'Logistic Regression']
        accuracies = [rf_acc, lr_acc]
        plt.figure(figsize=(5, 4))
        plt.bar(models, accuracies, color=['#4B9CD3', '#90EE90'])
        plt.ylabel('Accuracy (%)')
        plt.title('Model Accuracy Comparison')
        plt.tight_layout()

        chart_path = os.path.join('static', 'accuracy_chart.png')
        plt.savefig(chart_path)
        plt.close()

        return render_template('result.html',
                               rf_pred='Yes' if rf_pred == 1 else 'No',
                               lr_pred='Yes' if lr_pred == 1 else 'No',
                               rf_prob=round(rf_prob * 100, 2),
                               lr_prob=round(lr_prob * 100, 2),
                               rf_acc=rf_acc,
                               lr_acc=lr_acc,
                               chart='accuracy_chart.png')

    except Exception as e:
        return f"<h3>Error: {e}</h3>"

if __name__ == '__main__':
    app.run(debug=True)
