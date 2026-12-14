import os
import sys
from streamlit.testing.v1 import AppTest

def test_app_loads():
    # Make sure we load the app from the parent directory
    app_path = os.path.join(os.path.dirname(__file__), '..', 'app.py')
    
    # Initialize the AppTest
    at = AppTest.from_file(app_path)
    
    # Run the app with increased timeout
    at.run(timeout=30)
    
    # Assert there are no unhandled exceptions during the initial load
    assert not at.exception
    
    # Assert the title matches our professional tone update
    assert "Enterprise HR Analytics & Predictive Modeling Suite" in at.markdown[1].value

def test_app_tabs_and_dashboard():
    app_path = os.path.join(os.path.dirname(__file__), '..', 'app.py')
    at = AppTest.from_file(app_path)
    at.run(timeout=30)
    
    assert not at.exception
    
    # Check if the tabs exist
    assert len(at.tabs) == 4
    
    # We can check that the dashboard (tab 0) contains the Executive Summary
    dashboard_tab = at.tabs[0]
    markdown_texts = [md.value for md in dashboard_tab.markdown]
    assert any("Executive Summary" in md for md in markdown_texts)

def test_prediction_submission():
    app_path = os.path.join(os.path.dirname(__file__), '..', 'app.py')
    at = AppTest.from_file(app_path)
    at.run(timeout=30)
    
    assert not at.exception
    
    # Go to the ML Prediction System tab (tab 2)
    # The form might not be deeply accessible without interacting, but we can try to click the submit button
    if len(at.button) > 0:
        # Assuming the predict button is the only standard button outside the sidebar
        predict_button = at.button[0] 
        # Click it with increased timeout
        predict_button.click().run(timeout=30)
        
        # After clicking, verify no exceptions occurred in the prediction logic
        assert not at.exception
