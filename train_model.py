import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from preprocess import DataPreprocessor

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    DL_AVAILABLE = True
except ImportError as e:
    print(f"Warning: TensorFlow could not be imported ({e}). Deep learning models will be skipped.")
    DL_AVAILABLE = False

def build_deep_learning_model(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_and_evaluate():
    print("Starting preprocessing...")
    preprocessor = DataPreprocessor()
    X_train_scaled, X_test_scaled, y_train, y_test, cols, df = preprocessor.preprocess()
    
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    
    results = {}
    best_f1 = 0
    best_model_name = None
    best_model = None
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("screenshots", exist_ok=True)
    
    print("\nTraining Traditional ML Models:")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1 Score": f1}
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"screenshots/cm_{name.replace(' ', '_')}.png")
        plt.close()
        
    print(f"\nBest Model: {best_model_name} (F1: {best_f1:.4f})")
    joblib.dump(best_model, "models/best_model.pkl")
    
    if DL_AVAILABLE:
        print("\nTraining Deep Learning Model...")
        dl_model = build_deep_learning_model(X_train_scaled.shape[1])
        history = dl_model.fit(X_train_scaled, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=0)
        
        dl_loss, dl_acc = dl_model.evaluate(X_test_scaled, y_test, verbose=0)
        print(f"Deep Learning Model Accuracy: {dl_acc:.4f}")
        dl_model.save("models/dl_model.keras")
        
        # Plot Deep Learning History
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.plot(history.history['accuracy'], label='Train Acc')
        plt.plot(history.history['val_accuracy'], label='Val Acc')
        plt.legend()
        plt.title('DL Model Accuracy')
        
        plt.subplot(1,2,2)
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Val Loss')
        plt.legend()
        plt.title('DL Model Loss')
        plt.savefig("screenshots/dl_training_history.png")
        plt.close()
    
    return results, best_model_name

if __name__ == "__main__":
    train_and_evaluate()
