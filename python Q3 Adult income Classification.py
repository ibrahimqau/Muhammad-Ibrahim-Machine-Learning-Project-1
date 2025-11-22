import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import warnings
warnings.filterwarnings('ignore')

print("All libraries imported successfully!")


path_to_file = "C:/Users/Alvis/Documents/MLProject/adult.csv"  # DIRECT FILE PATH

column_names = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

df = pd.read_csv(
    path_to_file,
    names=column_names,
    na_values=' ?',
    skipinitialspace=True
)

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(df.head())


print("\n=== Dataset Overview ===")
print(df.info())

print("\n=== Missing values ===")
print(df.isnull().sum())

plt.figure(figsize=(4, 4))
sns.countplot(data=df, x='income')
plt.title('Income Distribution')
plt.show()

# Univariate plots
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

axes[0,0].hist(df['age'], bins=30, edgecolor='black')
axes[0,0].set_title('Age Distribution')

axes[0,1].hist(df['hours-per-week'], bins=30, edgecolor='black')
axes[0,1].set_title('Hours per Week')

education_counts = df['education'].value_counts().head(10)
axes[0,2].bar(education_counts.index, education_counts.values)
axes[0,2].set_title('Top 10 Education Levels')
axes[0,2].tick_params(axis='x', rotation=45)

workclass_counts = df['workclass'].value_counts()
axes[1,0].bar(workclass_counts.index, workclass_counts.values)
axes[1,0].set_title('Workclass Distribution')
axes[1,0].tick_params(axis='x', rotation=45)

marital_counts = df['marital-status'].value_counts()
axes[1,1].bar(marital_counts.index, marital_counts.values)
axes[1,1].set_title('Marital-status Distribution')
axes[1,1].tick_params(axis='x', rotation=45)

gender_counts = df['sex'].value_counts()
axes[1,2].bar(gender_counts.index, gender_counts.values)
axes[1,2].set_title('Gender Distribution')

plt.tight_layout()
plt.show()

# Correlation
numerical_features = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
df[numerical_features] = df[numerical_features].apply(pd.to_numeric, errors='coerce')
corr_df = df[numerical_features].dropna()

plt.figure(figsize=(7,5))
sns.heatmap(corr_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()


df_clean = df.copy()

for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        if df_clean[col].dtype == 'object':
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        else:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print("Missing values handled.")


df_clean['age_group'] = pd.cut(df_clean['age'], bins=[0,25,35,45,55,65,100],
                               labels=['18-25','26-35','36-45','46-55','56-65','65+'])

df_clean['capital_change'] = df_clean['capital-gain'] - df_clean['capital-loss']

df_clean['work_hours_category'] = pd.cut(df_clean['hours-per-week'],
                                         bins=[0,35,40,45,100],
                                         labels=['Part-time','Full-time','Overtime','Extra'])

education_mapping = {
    'Preschool': 'Elementary', '1st-4th': 'Elementary',
    '5th-6th': 'Middle', '7th-8th': 'Middle',
    '9th': 'High-School', '10th': 'High-School',
    '11th': 'High-School', '12th': 'High-School', 'HS-grad': 'High-School',
    'Some-college': 'College', 'Assoc-acdm': 'College', 'Assoc-voc': 'College',
    'Bachelors': 'Undergraduate', 'Masters': 'Graduate',
    'Prof-school': 'Graduate', 'Doctorate': 'Graduate'
}

df_clean['education_group'] = df_clean['education'].map(education_mapping)

print("Feature engineering completed.")


y = df_clean['income'].apply(lambda x: 1 if '>50K' in x else 0)
X = df_clean.drop('income', axis=1)

categorical_cols = X.select_dtypes(include=['object','category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()

print("Categorical columns:", categorical_cols)
print("Numerical columns:", numerical_cols)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)



numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

baseline_results = {}

for name, model in models.items():
    print(f"\n=== Training {name} ===")

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    baseline_results[name] = {
        'model': pipeline,
        'accuracy': accuracy,
        'roc_auc': roc_auc
    }

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(classification_report(y_test, y_pred))


comparison = pd.DataFrame({
    'Model': baseline_results.keys(),
    'Accuracy': [baseline_results[m]['accuracy'] for m in baseline_results],
    'ROC AUC': [baseline_results[m]['roc_auc'] for m in baseline_results]
})

print("\n=== Model Comparison ===")
print(comparison)

best_model_name = comparison.loc[comparison['Accuracy'].idxmax(), 'Model']
best_model = baseline_results[best_model_name]['model']

print(f"\nBest baseline model: {best_model_name}")
