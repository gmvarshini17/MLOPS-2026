import pandas as pd
import numpy as np
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_risk_model():
    # 1. Define File Paths (Using relative paths for your structure)
    data_path = 'Data/loan_risk_data.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: Could not find {data_path}. Please ensure the CSV is in the Data folder.")
        return

    # 2. Start MLflow Experiment
    mlflow.set_experiment("Loan_Risk_Project")

    with mlflow.start_run(run_name="RandomForest_Base_Run"):
        # --- DATA LOADING ---
        df = pd.read_csv(data_path)
        
        # --- PREPROCESSING ---
        # Initialize encoders for categorical columns
        le_dict = {}
        categorical_cols = ['EmploymentType', 'ResidenceType', 'PreviousDefault']
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dict[col] = le # Storing encoders if needed for later

        # Features and Target
        X = df.drop('RiskCategory', axis=1)
        y = df['RiskCategory']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # --- HYPERPARAMETERS ---
        params = {
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42
        }
        
        # --- TRAINING ---
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        # --- EVALUATION ---
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        # --- LOGGING TO MLFLOW ---
        # Log params
        mlflow.log_params(params)
        
        # Log metrics
        mlflow.log_metric("accuracy", acc)
        
        # Log a text file with the full report as an artifact
        with open("classification_report.txt", "w") as f:
            f.write(report)
        mlflow.log_artifact("classification_report.txt")

        # Log the actual model
        mlflow.sklearn.log_model(model, "loan_risk_rf_model")

        print("-" * 30)
        print(f"Model Training Complete!")
        print(f"Accuracy: {acc:.4f}")
        print("Run details logged to MLflow UI.")
        print("-" * 30)

if __name__ == "__main__":
    train_risk_model()