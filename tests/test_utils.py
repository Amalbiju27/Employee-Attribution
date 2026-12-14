import os
import sys
import pandas as pd
import pytest

# Add parent directory to path so we can import utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils import filter_dataframe, load_data, load_model

def test_load_data():
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert 'Attrition' in df.columns or 'Employee ID' in df.columns # Should have standard columns if data exists

def test_load_model():
    model = load_model()
    # It might be None if the model is not found, or a sklearn Pipeline
    # If the file exists, it should have a predict method
    if model is not None:
        assert hasattr(model, 'predict')
        assert hasattr(model, 'predict_proba')

def test_filter_dataframe():
    # Mock dataframe
    data = {
        'Gender': ['Male', 'Female', 'Male'],
        'Overtime': ['Yes', 'No', 'Yes'],
        'Remote Work': ['Yes', 'Yes', 'No'],
        'Job Satisfaction': [3, 4, 1]
    }
    df = pd.DataFrame(data)

    # Test no filters
    filtered_df = filter_dataframe(df, 'All', 'All', 'All', 'All')
    assert len(filtered_df) == 3

    # Test single filter (Gender)
    filtered_df = filter_dataframe(df, 'Male', 'All', 'All', 'All')
    assert len(filtered_df) == 2

    # Test numeric filter (Job Satisfaction)
    filtered_df = filter_dataframe(df, 'All', 'All', 'All', '3')
    assert len(filtered_df) == 1
    assert filtered_df.iloc[0]['Gender'] == 'Male'

    # Test multiple filters
    filtered_df = filter_dataframe(df, 'Male', 'Yes', 'Yes', 'All')
    assert len(filtered_df) == 1
    
    # Test filter resulting in empty dataframe
    filtered_df = filter_dataframe(df, 'Female', 'Yes', 'All', 'All')
    assert len(filtered_df) == 0
