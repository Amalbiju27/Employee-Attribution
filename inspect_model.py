import joblib
import traceback

try:
    preprocessor = joblib.load('preprocessor.pkl')
    imputer = joblib.load('imputer.pkl')
    model = joblib.load('best_attrition_model.pkl')
    
    print("Preprocessor features:", getattr(preprocessor, 'feature_names_in_', 'Not found'))
    print("Imputer features:", getattr(imputer, 'feature_names_in_', 'Not found'))
    print("Model features:", getattr(model, 'feature_names_in_', 'Not found'))
    
except Exception as e:
    traceback.print_exc()
