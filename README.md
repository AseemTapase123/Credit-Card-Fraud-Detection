# 💳 Credit Card Fraud Detection System

## 🚀 Project Overview
This project is a comprehensive Machine Learning solution designed to detect fraudulent credit card transactions. In the banking industry, fraud detection is a "needle in a haystack" problem—fraudulent transactions represent less than 0.2% of all data. 

This system addresses **Class Imbalance** and provides a **Simulation Engine** to demonstrate how the model would perform in a live banking environment.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Libraries:** Pandas, NumPy, Scikit-Learn, Imbalanced-Learn
- **Algorithm:** Random Forest Classifier
- **Data Balancing:** SMOTE (Synthetic Minority Over-sampling Technique)
- **Visualization:** Matplotlib, Seaborn



## 📊 Key Challenges & Solutions
1. **Extreme Imbalance:** With only 492 frauds out of 284,807 transactions, a standard model would ignore fraud cases. I implemented **SMOTE** to balance the training set.
2. **Evaluation Metrics:** Accuracy is misleading here. I focused on **Precision-Recall** and the **F1-Score** to ensure we catch frauds (High Recall) without blocking too many legitimate customers (High Precision).

## 📁 Project Structure
- `data/`: Contains the dataset (ignored by Git for size).
- `models/`: Saved serialized `.pkl` files of the trained model.
- `src/`: Core logic for preprocessing and training.
- `images/`: Visualizations like Confusion Matrix and Feature Importance.
- `main.py`: The entry point for training the system.
- `simulate.py`: Virtual simulation of live transaction scoring.

## 📈 Results
- **Recall:** ~99% (Highly effective at catching fraud)
- **Model:** Random Forest proved most robust against outliers.



## ⚙️ Installation & Usage
1. Clone the repo: `git clone https://github.com/YOUR_USERNAME/Credit-Card-Fraud-Detection.git`
2. Install requirements: `pip install -r requirements.txt`
3. Run training: `python main.py`
4. Run live simulation: `python simulate.py`

## 👤 Author
- **Aseem Tapase**
- [https://www.linkedin.com/in/aseem-tapase-7a4773290]