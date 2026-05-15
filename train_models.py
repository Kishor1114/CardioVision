# ================================
# train_models.py
# ================================
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv('cardio_Disease_file.csv')

# Features and Target
X = data[['height', 'weight', 'ap_lo', 'ap_hi', 'cholesterol',
          'gluc', 'smoke', 'alco', 'active', 'age']]
y = data['cardio']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# ============================
# Model 1: Random Forest
# ============================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# ============================
# Model 2: Logistic Regression
# ============================
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# Create models folder if not exists
import os
os.makedirs('models', exist_ok=True)

# Save both models
pickle.dump(rf_model, open('models/model_randomforest.pkl', 'wb'))
pickle.dump(lr_model, open('models/model_logistic.pkl', 'wb'))

print("✅ Models trained and saved successfully!")
