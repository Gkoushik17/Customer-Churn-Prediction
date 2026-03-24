import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Set visualization style
sns.set_theme(style="whitegrid")

def generate_synthetic_data(n_samples=1000):
    """Generates synthetic telecom customer data for demonstration purposes."""
    np.random.seed(42)
    data = {
        'CustomerID': range(1, n_samples + 1),
        'Tenure_Months': np.random.randint(1, 72, size=n_samples),
        'Monthly_Charges': np.random.uniform(20.0, 120.0, size=n_samples),
        'Total_Charges': np.zeros(n_samples), # Will calculate based on tenure
        'Internet_Service': np.random.choice(['DSL', 'Fiber optic', 'No'], size=n_samples, p=[0.3, 0.5, 0.2]),
        'Contract_Type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples, p=[0.5, 0.3, 0.2]),
        'Tech_Support': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.4, 0.6]),
        'Churn': np.zeros(n_samples) # Will calculate based on logic
    }
    df = pd.DataFrame(data)
    
    # Calculate Total Charges roughly
    df['Total_Charges'] = df['Tenure_Months'] * df['Monthly_Charges'] * np.random.uniform(0.9, 1.1, size=n_samples)
    
    # Logic to formulate Churn based on features (synthetic)
    churn_prob = np.zeros(n_samples)
    churn_prob += np.where(df['Contract_Type'] == 'Month-to-month', 0.4, 0.05)
    churn_prob += np.where(df['Internet_Service'] == 'Fiber optic', 0.2, 0.0)
    churn_prob -= np.where(df['Tenure_Months'] > 24, 0.3, 0.0)
    churn_prob -= np.where(df['Tech_Support'] == 'Yes', 0.15, 0.0)
    
    # Apply probabilities
    df['Churn'] = [1 if np.random.rand() < p else 0 for p in churn_prob]
    df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})
    
    return df

def preprocess_data(df):
    """Cleans and preprocesses the dataframe for ML."""
    # Drop CustomerID as it's not a predictor
    df_processed = df.drop('CustomerID', axis=1)
    
    # Encode categorical variables
    categorical_cols = ['Internet_Service', 'Contract_Type', 'Tech_Support']
    
    # Need to keep track of encoders for potential reverse transformations
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        encoders[col] = le
        
    # Encode target variable
    df_processed['Churn'] = df_processed['Churn'].map({'Yes': 1, 'No': 0})
    
    return df_processed, encoders

def train_and_evaluate(df):
    """Trains a Random Forest model and prints evaluation metrics."""
    # Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize and Train Model
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = rf_model.predict(X_test_scaled)
    
    # Evaluation
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature Importance
    print("\n--- Feature Importance ---")
    feature_importances = pd.DataFrame(
        {'Feature': X.columns, 'Importance': rf_model.feature_importances_}
    ).sort_values(by='Importance', ascending=False)
    print(feature_importances)
    
    return rf_model, feature_importances

if __name__ == "__main__":
    print("Generating Synthetic Telecom Data...")
    raw_data = generate_synthetic_data(2500)
    print(f"Dataset Shape: {raw_data.shape}")
    
    print("\nPreprocessing Data...")
    processed_data, _ = preprocess_data(raw_data)
    
    model, importances = train_and_evaluate(processed_data)
    print("\nPipeline Complete. Model is ready for deployment/inference.")
