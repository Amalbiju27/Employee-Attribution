import pandas as pd
train_df = pd.read_csv(r"C:\Users\VICTUS\Downloads\archive (15)\train.csv")
test_df = pd.read_csv(r"C:\Users\VICTUS\Downloads\archive (15)\test.csv")

print(train_df.head())
print(train_df.shape)
# ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold
)

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
# ---
print(train_df.describe())
# ---
train_df.columns
# ---
print(train_df.info())

# ---
print(train_df.isnull().sum())


# ---
train_df = train_df.drop_duplicates()

test_df = test_df.drop_duplicates()

print(train_df.shape)

print(test_df.shape)
# ---
train_df.select_dtypes(include='object').columns
# ---
train_df.select_dtypes(exclude='object').columns
# ---
print(train_df['Attrition'].value_counts())
# ---
print(
    train_df['Attrition'].value_counts(normalize=True) * 100
)
# ---
train_df.info()
# ---
sns.countplot(
    x='Attrition',
    data=train_df
)

plt.title("Attrition Distribution")

plt.show()
# ---
plt.figure(figsize=(6,5))

sns.countplot(
    x='Gender',
    data=train_df
)

plt.title("Gender Distribution")

plt.show()
# ---
plt.figure(figsize=(7,5))

sns.countplot(
    x='Gender',
    hue='Attrition',
    data=train_df
)

plt.title("Gender vs Attrition")

plt.show()
# ---
plt.figure(figsize=(12,6))

sns.countplot(
    y='Job Role',
    data=train_df,
    order=train_df['Job Role']
    .value_counts()
    .index
)

plt.title("Job Role Distribution")

plt.show()
# ---
plt.figure(figsize=(12,6))

sns.countplot(
    y='Job Role',
    hue='Attrition',
    data=train_df,
    order=train_df['Job Role']
    .value_counts()
    .index
)

plt.title("Job Role vs Attrition")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.histplot(
    train_df['Age'],
    kde=True
)

plt.title("Age Distribution")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Attrition',
    y='Age',
    data=train_df
)

plt.title("Age vs Attrition")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.histplot(
    train_df['Monthly Income'],
    kde=True
)

plt.title("Monthly Income Distribution")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Attrition',
    y='Monthly Income',
    data=train_df
)

plt.title("Monthly Income vs Attrition")

plt.show()
# ---
plt.figure(figsize=(6,5))

sns.countplot(
    x='Overtime',
    data=train_df
)

plt.title("Overtime Distribution")

plt.show()
# ---
plt.figure(figsize=(6,5))

sns.countplot(
    x='Overtime',
    hue='Attrition',
    data=train_df
)

plt.title("Overtime vs Attrition")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.countplot(
    x='Work-Life Balance',
    data=train_df
)

plt.title("Work-Life Balance")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.countplot(
    x='Work-Life Balance',
    hue='Attrition',
    data=train_df
)

plt.title("Work-Life Balance vs Attrition")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.countplot(
    x='Job Satisfaction',
    data=train_df
)

plt.title("Job Satisfaction")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.countplot(
    x='Job Satisfaction',
    hue='Attrition',
    data=train_df
)

plt.title("Job Satisfaction vs Attrition")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.histplot(
    train_df['Years at Company'],
    kde=True
)

plt.title("Years at Company Distribution")

plt.show()
# ---
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Attrition',
    y='Years at Company',
    data=train_df
)

plt.title("Years at Company vs Attrition")

plt.show()
# ---
numeric_df = train_df.select_dtypes(
    include=np.number
)

plt.figure(figsize=(16,12))

sns.heatmap(
    numeric_df.corr(),
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.show()
# ---
sns.pairplot(
    train_df[
        [
            'Age',
            'Monthly Income',
            'Years at Company'
        ]
    ]
)

plt.show()
# ---
train_df['Attrition'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    figsize=(6,6)
)

plt.title("Attrition Percentage")

plt.ylabel("")

plt.show()
# ---
def engineer_features(df):

    df = df.copy()

    rating_map = {
        'Poor': 1,
        'Low': 1,
        'Fair': 2,
        'Medium': 2,
        'Good': 3,
        'High': 3,
        'Excellent': 4,
        'Very High': 4
    }

    satisfaction_cols = [
        'Work-Life Balance',
        'Job Satisfaction',
        'Leadership Opportunities',
        'Innovation Opportunities',
        'Employee Recognition',
        'Company Reputation'
    ]

    available = [
        c for c in satisfaction_cols
        if c in df.columns
    ]

    for col in available:
        df[col] = df[col].map(rating_map)

    if available:

        df['Satisfaction_Score'] = (
            df[available].mean(axis=1)
        )

    if (
        'Monthly Income' in df.columns and
        'Number of Promotions' in df.columns
    ):

        df['Income_Per_Promotion'] = (
            df['Monthly Income'] /
            (df['Number of Promotions'] + 1)
        )

    if 'Years at Company' in df.columns:

        df['Tenure_Bucket'] = pd.cut(
            df['Years at Company'],
            bins=[0,2,5,10,100],
            labels=[
                '<2yr',
                '2-5yr',
                '5-10yr',
                '10+yr'
            ],
            include_lowest=True
        )

    if (
        'Overtime' in df.columns and
        'Work-Life Balance' in df.columns
    ):

        df['Overtime_Stress'] = (
            (df['Overtime'] == 'Yes').astype(int)
            *
            (5 - df['Work-Life Balance'])
        )

    return df
# ---
train_df = engineer_features(train_df)

test_df = engineer_features(test_df)

print(train_df.shape)

print(test_df.shape)
# ---
X_train = train_df.drop(
    'Attrition',
    axis=1
)

y_train = train_df['Attrition']

X_test = test_df.drop(
    'Attrition',
    axis=1
)

y_test = test_df['Attrition']
# ---
y_train = y_train.map({
    'Stayed': 0,
    'Left': 1
})

y_test = y_test.map({
    'Stayed': 0,
    'Left': 1
})
# ---
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

categorical_cols = X_train.select_dtypes(
    include=['object', 'category']
).columns

numerical_cols = X_train.select_dtypes(
    exclude=['object', 'category']
).columns

preprocessor = ColumnTransformer([
    (
        'cat',
        OneHotEncoder(handle_unknown='ignore'),
        categorical_cols
    ),
    (
        'num',
        'passthrough',
        numerical_cols
    )
])
# ---
X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)

print(X_train_processed.shape)

print(X_test_processed.shape)
# ---
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='most_frequent')

X_train_processed = imputer.fit_transform(
    X_train_processed
)

X_test_processed = imputer.transform(
    X_test_processed
)

print(np.isnan(X_train_processed).sum())

print(np.isnan(X_test_processed).sum())
# ---
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = (
    smote.fit_resample(
        X_train_processed,
        y_train
    )
)

print(X_train_resampled.shape)

print(y_train_resampled.value_counts())
# ---
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(
    X_train_resampled,
    y_train_resampled
)
# ---
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_model.fit(
    X_train_resampled,
    y_train_resampled
)
# ---
from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    learning_rate=0.05,
    max_depth=6,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42
)

xgb_model.fit(
    X_train_resampled,
    y_train_resampled
)
# ---
lr_pred = lr_model.predict(
    X_test_processed
)

rf_pred = rf_model.predict(
    X_test_processed
)

xgb_pred = xgb_model.predict(
    X_test_processed
)
# ---
lr_prob = lr_model.predict_proba(
    X_test_processed
)[:,1]

rf_prob = rf_model.predict_proba(
    X_test_processed
)[:,1]

xgb_prob = xgb_model.predict_proba(
    X_test_processed
)[:,1]
# ---
comparison_df = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'Random Forest',
        'XGBoost'
    ],

    'Accuracy': [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, xgb_pred)
    ]
})

print(comparison_df)
# ---
print("XGBoost Metrics")

print(
    "Accuracy:",
    accuracy_score(y_test, xgb_pred)
)

print(
    "Precision:",
    precision_score(y_test, xgb_pred)
)

print(
    "Recall:",
    recall_score(y_test, xgb_pred)
)

print(
    "F1 Score:",
    f1_score(y_test, xgb_pred)
)

print(
    "ROC AUC:",
    roc_auc_score(y_test, xgb_prob)
)
# ---
print(
    classification_report(
        y_test,
        xgb_pred
    )
)
# ---
cm = confusion_matrix(
    y_test,
    xgb_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Stayed','Left'],
    yticklabels=['Stayed','Left']
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()
# ---
fpr, tpr, _ = roc_curve(
    y_test,
    xgb_prob
)

plt.figure(figsize=(7,5))

plt.plot(
    fpr,
    tpr,
    label='XGBoost'
)

plt.plot(
    [0,1],
    [0,1],
    '--'
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.show()
# ---
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    xgb_model,
    X_train_resampled,
    y_train_resampled,
    cv=5,
    scoring='f1'
)

print(scores)

print(scores.mean())
# ---
feature_names = preprocessor.get_feature_names_out()

importances = xgb_model.feature_importances_

min_length = min(
    len(feature_names),
    len(importances)
)

importance_df = pd.DataFrame({
    'Feature': feature_names[:min_length],
    'Importance': importances[:min_length]
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

importance_df.head(10)
# ---
top_features = importance_df.head(10)

plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=top_features
)

plt.title("Top 10 Important Features")

plt.show()
# ---
import joblib

joblib.dump(
    xgb_model,
    'best_attrition_model.pkl'
)

joblib.dump(
    preprocessor,
    'preprocessor.pkl'
)

joblib.dump(
    imputer,
    'imputer.pkl'
)
# ---
sample = X_test.iloc[[0]]

sample_processed = preprocessor.transform(sample)

sample_processed = imputer.transform(
    sample_processed
)

prediction = xgb_model.predict(
    sample_processed
)

probability = xgb_model.predict_proba(
    sample_processed
)

print("Prediction:", prediction)

print("Probability:", probability)
# ---
plt.figure(figsize=(8,5))

sns.barplot(
    x='Model',
    y='Accuracy',
    data=comparison_df
)

plt.ylim(0,1)

plt.title("Final Model Accuracy Comparison")

plt.show()
# ---
best_model = comparison_df.sort_values(
    by='Accuracy',
    ascending=False
)

best_model.head(1)
# ---

# ---
