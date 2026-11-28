import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Student Pass Predictor", page_icon="🎓")
st.title("🎓 Student Pass Prediction App")
st.write("Enter student details and predict the pass result.")

df = pd.read_csv("student_pass.csv")
X = df.drop("Pass", axis=1)
y = df["Pass"]
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X, y)

study = st.slider("Study Hours per Day", 0.0, 12.0, 6.0)
attendance = st.slider("Attendance (%)", 40, 100, 85)
previous = st.slider("Previous Score", 0, 100, 72)
practice = st.slider("Practice Tests", 0, 20, 8)
sleep = st.slider("Sleep Hours", 3.0, 12.0, 7.0)

if st.button("Predict Result"):
    result = model.predict([[study, attendance, previous, practice, sleep]])[0]
    if result == 1:
        st.success("Prediction: PASS 🎉")
    else:
        st.warning("Prediction: NOT PASS")
