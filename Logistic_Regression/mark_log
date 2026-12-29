import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

X = np.array([[1, 40], [2, 50], [3, 55], [4, 65]])
y = np.array([0, 0, 0, 1])

model = LogisticRegression().fit(X, y)

new_student = np.array([[3, 60]])
print("Prediction:", model.predict(new_student)[0])
print("Probabilities:", np.round(model.predict_proba(new_student)[0], 4))

y_pred = model.predict(X)
print("Accuracy:", accuracy_score(y, y_pred))
print("Precision:", precision_score(y, y_pred, zero_division=0))
print("Recall:", recall_score(y, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))
