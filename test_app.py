import json
import pandas as pd
import flask_app
import joblib

app = flask_app.app
app.testing = True
client = app.test_client()

print("--- END TO END TESTING SCRIPT ---")

# 1. Test /api/charts with valid data
print("\n[TEST 1] Testing /api/charts with normal data")
res = client.get('/api/charts')
if res.status_code == 200:
    data = res.get_json()
    print("OK Charts API works")
    print("  KPIs:", data['kpis'])
    print("  Charts returned:", list(data['charts'].keys()))
else:
    print("FAIL Charts API failed:", res.get_json())

# 2. Test /api/predict with full valid data
print("\n[TEST 2] Testing /api/predict with full payload")
payload = {
    'Age': 30, 'Gender': 'Male', 'Marital Status': 'Single', 'Education Level': 'Bachelor',
    'Number of Dependents': 0, 'Distance from Home': 10, 'Job Role': 'Sales Executive',
    'Job Level': 'Entry', 'Monthly Income': 5000, 'Years at Company': 5, 'Company Tenure': 5,
    'Company Size': 'Medium', 'Remote Work': 'Yes', 'Overtime': 'Yes', 'Performance Rating': 'Good',
    'Number of Promotions': 0, 'Work-Life Balance': 3, 'Job Satisfaction': 3,
    'Employee Recognition': 'Low', 'Leadership Opportunities': 'Low', 'Innovation Opportunities': 'Low'
}
res = client.post('/api/predict', json=payload)
if res.status_code == 200:
    print("OK Prediction API works with full payload")
    print("  Result:", res.get_json())
else:
    print("FAIL Prediction API failed:", res.status_code, res.get_json())

# 3. Test /api/predict with partial data (simulating missing form fields)
print("\n[TEST 3] Testing /api/predict with missing inputs (should use mode fallback)")
res = client.post('/api/predict', json={'Age': 30, 'Monthly Income': 5000})
if res.status_code == 200:
    print("OK Prediction API fallback works")
    print("  Result:", res.get_json())
else:
    print("FAIL Prediction API fallback failed:", res.status_code, res.get_json())

# 4. Test Error Handling (Empty DataFrame)
print("\n[TEST 4] Testing /api/charts with empty dataframe")
# Temporarily override load_data
old_load = flask_app.load_data
flask_app.load_data = lambda: pd.DataFrame()
res = client.get('/api/charts')
if res.status_code == 400:
    print("OK Empty dataframe correctly handled in /api/charts")
else:
    print("FAIL Empty dataframe NOT handled correctly. Status:", res.status_code)

print("\n[TEST 5] Testing /api/predict with empty dataset context")
res = client.post('/api/predict', json={'Age': 30})
if res.status_code == 500:
    print("✓ Empty dataframe correctly handled in /api/predict")
else:
    print("✗ Empty dataframe NOT handled correctly in predict. Status:", res.status_code)

# Restore load_data
flask_app.load_data = old_load

print("\n--- ALL API TESTS COMPLETED ---")
