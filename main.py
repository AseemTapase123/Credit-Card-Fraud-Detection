import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from imblearn.over_sampling import SMOTE
import joblib # For saving the model

# --- PHASE 1: DATA LOADING & CLEANING ---
def load_data(path):
    print("📂 Loading dataset...")
    df = pd.read_csv(path)
    
    # Scaling 'Amount' (The only column not scaled in this specific dataset)
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    
    # Drop original Time and Amount
    df.drop(['Time', 'Amount'], axis=1, inplace=True)
    return df

# --- PHASE 2: HANDLING IMBALANCE & TRAINING ---
def train_fraud_model(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    print("⚖️ Applying SMOTE to balance the data...")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    
    print(f"📊 Original shape: {y.value_counts().to_dict()}")
    print(f"📊 Resampled shape: {pd.Series(y_res).value_counts().to_dict()}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

    print("🤖 Training Random Forest Model (this may take a moment)...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_test, y_test

# --- PHASE 3: EVALUATION ---
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    print("\n--- 📈 Model Performance Report ---")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
    plt.title('Fraud Detection Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('images/confusion_matrix.png')
    print("✅ Confusion Matrix saved to images/")

if __name__ == "__main__":
    # Ensure you have downloaded creditcard.csv and put it in /data folder
    DATA_PATH = 'data/creditcard.csv'
    
    try:
        data = load_data(DATA_PATH)
        model, X_test, y_test = train_fraud_model(data)
        evaluate_model(model, X_test, y_test)
        
        # Save the model for later use (Deployment)
        joblib.dump(model, 'models/fraud_model.pkl')
        print("💾 Model saved to models/folder")
        
    except FileNotFoundError:
        print("❌ Error: creditcard.csv not found in data/ folder. Please download it from Kaggle.")

        # Add this to main.py to see what the model is thinking
importances = model.feature_importances_
indices = np.argsort(importances)[-10:] # Top 10 features

plt.figure(figsize=(10,6))
plt.title('Top 10 Features Detecting Fraud')
plt.barh(range(len(indices)), importances[indices], color='b', align='center')
plt.yticks(range(len(indices)), [f'V{i}' for i in indices])
plt.xlabel('Relative Importance')
plt.savefig('images/feature_importance.png')