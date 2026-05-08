import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

class DataPreprocessor:
    def __init__(self, data_path="dataset/predictive_maintenance.csv"):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}. Please run dataset/generate_data.py first.")
        self.df = pd.read_csv(self.data_path)
        return self.df
        
    def clean_data(self, df):
        # Drop identifiers that are not useful for prediction
        if 'UDI' in df.columns:
            df = df.drop(['UDI', 'Product ID'], axis=1, errors='ignore')
            
        # Handle missing values
        df = df.dropna()
        
        # Remove Outliers using IQR for numerical features
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if col != 'Machine failure':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
                
        return df
        
    def feature_engineering(self, df):
        # Create temperature difference feature
        if 'Air temperature [K]' in df.columns and 'Process temperature [K]' in df.columns:
            df['Temp_Diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
            
        # Power feature: Rotational speed * Torque
        if 'Rotational speed [rpm]' in df.columns and 'Torque [Nm]' in df.columns:
            df['Power'] = df['Rotational speed [rpm]'] * df['Torque [Nm]']
            
        return df
        
    def preprocess(self, test_size=0.2, random_state=42):
        df = self.load_data()
        df = self.clean_data(df)
        df = self.feature_engineering(df)
        
        # Encoding categorical features
        if 'Type' in df.columns:
            df['Type'] = self.label_encoder.fit_transform(df['Type'])
            
        X = df.drop('Machine failure', axis=1)
        y = df['Machine failure']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        
        # Scaling
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Ensure models dir exists
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.scaler, "models/scaler.pkl")
        joblib.dump(self.label_encoder, "models/label_encoder.pkl")
        
        # Also return original df for EDA and columns for feature names
        return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, self.df

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, cols, df = preprocessor.preprocess()
    print("Preprocessing completed. Train shape:", X_train.shape)
