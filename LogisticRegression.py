import numpy as np
import pandas as pd
from Train_test import train_test
from sklearn.linear_model import LogisticRegression

df = pd.DataFrame({
    "StudyHours": [
        1, 2, 2, 3, 3,
        4, 4, 5, 5, 6,
        6, 7, 7, 8, 8,
        9, 9, 10, 10, 11,
        12
    ],

    "Attendance": [
        50, 55, 60, 58, 65,
        62, 70, 68, 75, 72,
        80, 78, 85, 82, 88,
        86, 90, 89, 94, 95,
        98
    ],

    "Pass": [
        0, 0, 0, 0, 0,
        0, 0, 1, 0, 1,
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
        1
    ]
})
# Q2: Implement Logistic Regression from scratch
# Include: sigmoid, log-loss, gradient, weight update
# Test on binary classification problem
# Plot decision boundary
class MyLogisticRegression:
    def __init__(self):
        self