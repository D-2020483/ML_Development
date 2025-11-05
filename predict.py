import joblib
import numpy as np

# Load trained model
model = joblib.load("model/trained_model.pkl")

# Predict genre
def predict_genre(age, gender):
    X_new = np.array([[age, gender]])
    prediction = model.predict(X_new)
    return prediction[0]

# Test
result = model.predict([[20, 0]])
print(result)
