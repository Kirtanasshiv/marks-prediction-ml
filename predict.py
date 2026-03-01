import joblib
import pandas as pd

model = joblib.load("marks_model.pkl")

hours = float(input("Enter study hours: "))
input_data = pd.DataFrame([[hours]], columns=["Hours"])

prediction = model.predict(input_data)

print(f"Predicted Marks: {prediction[0]:.2f}")