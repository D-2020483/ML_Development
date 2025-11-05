import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib
import numpy as np
import os

# load dataset
data = pd.read_csv('data.csv')
print(data.head())

# encode categorical variables
le = LabelEncoder()
data['genre'] = le.fit_transform(data['genre'])
print(data)

# Separate features to make prediction (X) and target (y)
X = data.drop('genre', axis=1)
y = data['genre']

# split into train and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val,X_test,y_val,y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
#print("Training data:")
#print(X_train)
#print(y_train)
#print("Validation data:")
#print(X_val)
#print(y_val)
#print("Test data:")
#print(X_test)
#print(y_test)

print("Model trained successfully!")
print(model)

#Evaluate
y_pred = model.predict(X_test)#model new songs in test set
cm = confusion_matrix(y_test, y_pred)# model get the real answer
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()


#Learning Curve
train_sizes, train_scores, test_scores = learning_curve(model, X, y, cv=3)
plt.plot(train_sizes, np.mean(train_scores, axis=1), label='Training score')
plt.plot(train_sizes, np.mean(test_scores, axis=1), label='Validation score')
plt.title("Learning Curve")
plt.xlabel("Training examples")
plt.ylabel("Score")
plt.legend()
plt.show()

#Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/trained_model.pkl")
print("Model trained and saved successfully!")