# Student Score Predictor using Machine Learning in Python

## Main Purpose of the project
A Machine Learning project that predicts a student's exam score based on
their study hours and sleep hours using Linear Regression algorithm.

## Working of the Project
1. Loads a dataset of 120 students with their study hours, sleep hours and marks
2. Trains a Linear Regression model on 80% of the data (96 students)
3. Tests the model on remaining 20% of data (24 students)
4. Achieves 74% accuracy with Mean Absolute Error of 7.74 marks
5. Takes new input and predicts the expected score

## Features
- Trains a real Machine Learning model
- Evaluates model accuracy using MAE and R2 Score
- Predicts score for any new student input
- Visualizes Actual vs Predicted scores on a graph

## What I got to learn
- Data preparation with Pandas
- Splitting data into train and test sets
- Training a Linear Regression model with Scikit-learn
- Evaluating ML models using MAE and R2 Score
- Visualizing predictions with Matplotlib

## Steps to run
1. Make sure Python is installed
2. Install required libraries:
pip install pandas scikit-learn matplotlib
3. Download the dataset and place it as student_scores.csv
4. Run this command:
python predictor.py
5. Enter study hours and sleep hours when prompted

## Tech used
- Python
- Pandas
- Scikit-learn
- Matplotlib
