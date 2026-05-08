import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("student_performance_600_unique.csv")

# Convert target
data["Final_Result"] = data["Final_Result"].map({"Pass": 1, "Fail": 0})

# Add slight noise (avoid overfitting)
np.random.seed(42)
data["Previous_Marks"] += np.random.normal(0, 5, len(data))
data["Assignments"] += np.random.normal(0, 5, len(data))

# Features & target
X = data.drop(["Student_ID", "Final_Result"], axis=1)
y = data["Final_Result"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ✅ Print only ONCE
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Test prediction (fixed warning)
new_student = pd.DataFrame(
    [[5, 85, 75, 80, 78]],
    columns=X.columns
)

prediction = model.predict(new_student)

print("\nNew Student Prediction:", "PASS ✅" if prediction[0] == 1 else "FAIL ❌")