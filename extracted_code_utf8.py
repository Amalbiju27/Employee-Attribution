import pandas as pd
train_df = pd.read_csv(r"C:\Users\VICTUS\Downloads\archive (15)\train.csv")
test_df = pd.read_csv(r"C:\Users\VICTUS\Downloads\archive (15)\test.csv")

print(train_df.head())
print(train_df.shape)

print(train_df.describe())

train_df.columns

print(train_df.info())


print(train_df.isnull().sum())



import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Attrition', data=train_df)

plt.title("Employee Attrition Distribution")
plt.show()

sns.countplot(x='Gender', hue='Attrition', data=train_df)

plt.title("Gender vs Attrition")

plt.show()

plt.figure(figsize=(10,5))

sns.histplot(train_df['Age'], bins=30, kde=True)

plt.title("Age Distribution")

plt.show()

plt.figure(figsize=(10,5))

sns.histplot(train_df['Monthly Income'], bins=30, kde=True)

plt.title("Monthly Income Distribution")

plt.show()

plt.figure(figsize=(8,5))

sns.boxplot(
    x='Attrition',
    y='Monthly Income',
    data=train_df
)

plt.title("Monthly Income vs Attrition")

plt.show()

sns.countplot(
    x='Work-Life Balance',
    hue='Attrition',
    data=train_df
)

plt.title("Work-Life Balance vs Attrition")

plt.show()

sns.countplot(
    x='Job Satisfaction',
    hue='Attrition',
    data=train_df
)

plt.title("Job Satisfaction vs Attrition")

plt.show()

sns.countplot(
    x='Overtime',
    hue='Attrition',
    data=train_df
)

plt.title("Overtime vs Attrition")

plt.show()

sns.countplot(
    x='Remote Work',
    hue='Attrition',
    data=train_df
)

plt.title("Remote Work vs Attrition")

plt.show()

sns.countplot(
    x='Leadership Opportunities',
    hue='Attrition',
    data=train_df
)

plt.title("Leadership Opportunities vs Attrition")

plt.show()

sns.countplot(
    x='Innovation Opportunities',
    hue='Attrition',
    data=train_df
)

plt.title("Innovation Opportunities vs Attrition")

plt.show()

sns.countplot(
    x='Employee Recognition',
    hue='Attrition',
    data=train_df
)

plt.title("Employee Recognition vs Attrition")

plt.show()

plt.figure(figsize=(8,5))

sns.boxplot(
    x='Attrition',
    y='Number of Promotions',
    data=train_df
)

plt.title("Promotions vs Attrition")

plt.show()

sns.countplot(
    x='Company Reputation',
    hue='Attrition',
    data=train_df
)

plt.title("Company Reputation vs Attrition")

plt.show()

temp_df = train_df.copy()

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in temp_df.select_dtypes(include='object').columns:
    temp_df[col] = le.fit_transform(temp_df[col])

plt.figure(figsize=(18,12))

sns.heatmap(
    temp_df.corr(),
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

df = train_df.copy()

import numpy as np
num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

df.head()

combined_df = pd.concat(
    [train_df, test_df],
    axis=0
)

combined_df = pd.get_dummies(
    combined_df,
    drop_first=True
)

train_processed = combined_df.iloc[:len(train_df)]

test_processed = combined_df.iloc[len(train_df):]

print(train_processed.shape)

print(test_processed.shape)

X_train = train_processed.drop(
    ['Employee ID', 'Attrition_Stayed'],
    axis=1
)

y_train = train_processed['Attrition_Stayed']

X_test = test_processed.drop(
    ['Employee ID', 'Attrition_Stayed'],
    axis=1
)

y_test = test_processed['Attrition_Stayed']

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(
    X_train_scaled,
    y_train
)

lr_pred = lr_model.predict(
    X_test_scaled
)

from sklearn.metrics import accuracy_score

lr_accuracy = accuracy_score(
    y_test,
    lr_pred
)

print(
    "Logistic Regression Accuracy:",
    lr_accuracy
)

from sklearn.metrics import classification_report

print(classification_report(y_test, lr_pred))

from sklearn.metrics import classification_report

print(
    classification_report(
        y_test,
        lr_pred
    )
)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    y_test,
    lr_pred
)

print(cm)

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title(
    "Logistic Regression Confusion Matrix"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier( random_state=42)

dt_model.fit(
    X_train_scaled,
    y_train
)

dt_pred = dt_model.predict(
    X_test_scaled
)

dt_accuracy = accuracy_score(
    y_test,
    dt_pred
)

print(
    "Decision Tree Accuracy:",
    dt_accuracy
)

print(
    classification_report(
        y_test,
        dt_pred
    )
)

dt_cm = confusion_matrix(
    y_test,
    dt_pred
)

print(dt_cm)

plt.figure(figsize=(5,4))

sns.heatmap(
    dt_cm,
    annot=True,
    fmt='d'
)

plt.title(
    "Decision Tree Confusion Matrix"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

rf_model.fit(
    X_train_scaled,
    y_train
)

rf_pred = rf_model.predict(
    X_test_scaled
)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print(
    "Random Forest Accuracy:",
    rf_accuracy
)

print(
    classification_report(
        y_test,
        rf_pred
    )
)

rf_cm = confusion_matrix(
    y_test,
    rf_pred
)

print(rf_cm)

plt.figure(figsize=(5,4))

sns.heatmap(
    rf_cm,
    annot=True,
    fmt='d'
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

from xgboost import XGBClassifier
xgb_model = XGBClassifier()


xgb_model.fit(
    X_train_scaled,
    y_train
)

xgb_pred = xgb_model.predict(
    X_test_scaled
)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_pred
)

print(
    "XGBoost Accuracy:",
    xgb_accuracy
)

print(
    classification_report(
        y_test,
        xgb_pred
    )
)

xgb_cm = confusion_matrix(
    y_test,
    xgb_pred
)

print(xgb_cm)

plt.figure(figsize=(5,4))

sns.heatmap(
    xgb_cm,
    annot=True,
    fmt='d'
)

plt.title(
    "XGBoost Confusion Matrix"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

models = pd.DataFrame({

    'Model': [
        'Logistic Regression',
        'Decision Tree',
        'Random Forest',
        'XGBoost'
    ],

    'Accuracy': [
        lr_accuracy,
        dt_accuracy,
        rf_accuracy,
        xgb_accuracy
    ]
})

print(models)

plt.figure(figsize=(8,5))

sns.barplot(
    x='Model',
    y='Accuracy',
    data=models
)

plt.title(
    "Model Accuracy Comparison"
)

plt.xticks(rotation=10)

plt.show()

importance = pd.DataFrame({

    'Feature': X_train.columns,

    'Coefficient': lr_model.coef_[0]
})

importance['Absolute Coefficient'] = abs(
    importance['Coefficient']
)

importance = importance.sort_values(
    by='Absolute Coefficient',
    ascending=False
)

print(
    importance.head(10)
)

plt.figure(figsize=(10,6))

sns.barplot(
    x='Absolute Coefficient',
    y='Feature',
    data=importance.head(10)
)

plt.title(
    "Top Features Influencing Employee Retention"
)

plt.show()

print(
    importance[
        ['Feature', 'Coefficient']
    ].head(15)
)

import joblib
joblib.dump(
    lr_model,
    'attrition_model.pkl'
)

joblib.dump(
    scaler,
    'scaler.pkl'
)

loaded_model = joblib.load(
    'attrition_model.pkl'
)

loaded_scaler = joblib.load(
    'scaler.pkl'
)

sample_prediction = loaded_model.predict(
    X_test_scaled[:5]
)

print(sample_prediction)


