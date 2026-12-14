import json
import urllib.request
import urllib.error
import threading
import time
import os
import sys

# Add path to the directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask_app import app

def test_routes():
    with app.test_client() as client:
        print("Testing /api/charts...")
        res = client.get('/api/charts')
        print("Charts status:", res.status_code)
        if res.status_code != 200:
            print("Charts error:", res.json)
        else:
            print("Charts returned successfully.")
            
        print("Testing /api/predict...")
        payload = {
            "Age": 30,
            "Gender": "Male",
            "Marital Status": "Single",
            "Education Level": "Bachelor",
            "Number of Dependents": 0,
            "Distance from Home": 10,
            "Job Role": "Sales Executive",
            "Job Level": "Entry",
            "Monthly Income": 5000,
            "Years at Company": 5,
            "Company Tenure": 5,
            "Company Size": "Medium",
            "Remote Work": "No",
            "Overtime": "Yes",
            "Performance Rating": "High",
            "Number of Promotions": 0,
            "Work-Life Balance": "3",
            "Job Satisfaction": "3",
            "Employee Recognition": "Medium",
            "Leadership Opportunities": "Low",
            "Innovation Opportunities": "Low"
        }
        res = client.post('/api/predict', json=payload)
        print("Predict status:", res.status_code)
        if res.status_code != 200:
            print("Predict error:", res.json)
        else:
            print("Predict response:", res.json)

if __name__ == "__main__":
    test_routes()
