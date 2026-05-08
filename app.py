import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Title
st.title("🎓 Student Performance Prediction System")

st.write("Predict whether a student will PASS or FAIL")

# Load data
data = pd.read_csv("student_performance_600_unique.csv")

# Convert target
data["Final_Result"] = data["Final_Result"].map({"Pass": 1, "Fail": 0})

# Add noise
np.random.seed(42)
data["Previous_Marks"] += np.random.normal(0, 5, len(data))
data["Assignments"] += np.random.normal(0, 5, len(data))

# Features
X = data.drop(["Student_ID", "Final_Result"], axis=1)
y = data["Final_Result"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Input section
st.subheader("Enter Student Details")

study_hours = st.slider("Study Hours", 0, 10, 5)
attendance = st.slider("Attendance (%)", 0, 100, 75)
previous_marks = st.slider("Previous Marks", 0, 100, 60)
assignments = st.slider("Assignments Score", 0, 100, 60)
internal_marks = st.slider("Internal Marks", 0, 100, 60)

# Prediction
if st.button("Predict Result"):
    input_data = pd.DataFrame(
        [[study_hours, attendance, previous_marks, assignments, internal_marks]],
        columns=X.columns
    )

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Student will PASS")
    else:
        st.error("❌ Student may FAIL")

# 📊 Better Graph
st.subheader("📊 Study Hours vs Previous Marks")

fig, ax = plt.subplots()
ax.scatter(data["Study_Hours"], data["Previous_Marks"])
ax.set_xlabel("Study Hours")
ax.set_ylabel("Previous Marks")
ax.set_title("Relationship Between Study Hours and Marks")

st.pyplot(fig)