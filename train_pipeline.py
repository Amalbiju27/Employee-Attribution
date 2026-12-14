import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

# Handle optional XGBoost
try:
    from xgboost import XGBClassifier
    use_xgb = True
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    use_xgb = False

def train_and_save_pipeline():
    print("Loading data...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base_dir, 'train.csv'))
    
    # Target definition (Stayed=1, Left=0)
    y = (df['Attrition'] == 'Stayed').astype(int)
    X = df.drop(['Employee ID', 'Attrition'], axis=1, errors='ignore')
    
    # Feature Categorization
    numeric_features = [
        'Age', 'Years at Company', 'Monthly Income', 'Number of Promotions', 
        'Distance from Home', 'Number of Dependents', 'Company Tenure'
    ]
    
    # Define exact ordinal categories based on unique values found previously
    ordinal_features = [
        'Work-Life Balance', 'Job Satisfaction', 'Performance Rating', 
        'Employee Recognition', 'Job Level'
    ]
    ordinal_categories = [
        ['Poor', 'Fair', 'Good', 'Excellent'],           # Work-Life Balance
        ['Low', 'Medium', 'High', 'Very High'],          # Job Satisfaction
        ['Below Average', 'Low', 'Average', 'High'],     # Performance Rating
        ['Low', 'Medium', 'High', 'Very High'],          # Employee Recognition
        ['Entry', 'Mid', 'Senior']                       # Job Level
    ]
    
    nominal_features = [
        col for col in X.columns if col not in numeric_features and col not in ordinal_features
    ]
    
    print("Building Preprocessing Pipeline...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('ord', OrdinalEncoder(categories=ordinal_categories), ordinal_features),
            ('nom', OneHotEncoder(handle_unknown='ignore'), nominal_features)
        ])
    
    print("Initializing Model...")
    if use_xgb:
        # Calculate scale_pos_weight
        num_neg = (y == 0).sum()
        num_pos = (y == 1).sum()
        # Since 'Stayed' is 1 (majority) and 'Left' is 0 (minority), the imbalance is mostly on 0.
        # XGBoost handles scale_pos_weight for class 1.
        # So we might not need scale_pos_weight if class 1 is majority, 
        # but let's use standard balanced settings or let XGBoost handle it.
        model = XGBClassifier(
            scale_pos_weight=num_neg/num_pos, # Balances weight towards the minority class
            eval_metric='logloss',
            random_state=42
        )
        print("Using XGBoost Classifier")
    else:
        model = RandomForestClassifier(class_weight='balanced', random_state=42)
        print("Using RandomForest Classifier (XGBoost not installed)")
        
    # Full Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    print("Training Pipeline...")
    pipeline.fit(X, y)
    
    # Save the pipeline
    save_path = os.path.join(base_dir, 'model_pipeline.pkl')
    joblib.dump(pipeline, save_path)
    print(f"✅ Success! Full pipeline saved to {save_path}")

if __name__ == '__main__':
    train_and_save_pipeline()
