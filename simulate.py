import pandas as pd
import joblib
import numpy as np

# 1. Load the trained model
try:
    model = joblib.load('models/fraud_model.pkl')
    print("✅ Model loaded successfully!")
except:
    print("❌ Model not found! Run main.py first.")
    exit()

# 2. Simulate a "Live" Transaction
# We will create a fake transaction data point
# In a real bank, this would come from a swiped card
def simulate_transaction():
    print("\n--- 💳 Processing New Transaction ---")
    
    # Let's take a random sample from the test data logic 
    # (Simplified for simulation: generating 29 random features)
    fake_data = np.random.randn(1, 29) 
    
    prediction = model.predict(fake_data)
    probability = model.predict_proba(fake_data)

    if prediction[0] == 1:
        print("🚨 [ALERT] FRAUD DETECTED!")
        print(f"Confidence: {probability[0][1]*100:.2f}%")
        print("Action: Transaction Blocked & User Notified via SMS.")
    else:
        print("✅ [SUCCESS] Transaction Approved.")
        print(f"Fraud Probability: {probability[0][1]*100:.2f}%")

if __name__ == "__main__":
    for i in range(3): # Simulate 3 transactions
        simulate_transaction()