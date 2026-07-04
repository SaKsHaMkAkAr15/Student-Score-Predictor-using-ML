import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

#  Loading Data 
df = pd.read_csv("student_study_hours_dataset.csv")
print(df.head())
print(f"Total students: {len(df)}")

#   Preparing Data 
X = df[["study_hours", "sleep_hours"]]  # input features
y = df["marks_obtained"]                # output to predict

#   Splitting into Train and Test 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining data: {len(X_train)} students")
print(f"Testing data: {len(X_test)} students")

#  Training of the Model 
model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel trained successfully!")

# Testing of the Model 
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Absolute Error: {round(mae, 2)}")
print(f"R2 Score: {round(r2, 2)}")

#  Prediction for a New Student 
print("\n--- Predict Student Score ---")
study = float(input("Enter study hours: "))
sleep = float(input("Enter sleep hours: "))
prediction = model.predict(pd.DataFrame([[study, sleep]], columns=["study_hours", "sleep_hours"]))
print(f"Predicted Score: {round(prediction[0], 1)}")

# Visualization of Actual vs Predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, color="blue", alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linewidth=2)
plt.title("Actual vs Predicted")
plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")
plt.show()