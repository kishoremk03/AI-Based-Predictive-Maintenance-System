# AI-Based Predictive Maintenance System

## 📌 Project Overview
This project is an end-to-end AI-Based Predictive Maintenance System developed to predict machine failures using sensor and operational data. It leverages Machine Learning, Deep Learning (TensorFlow/Keras), PySpark, and a Streamlit-based interactive web dashboard. 

## 🚀 Features
- **Data Preprocessing:** Handling missing values, outliers, feature scaling, and label encoding.
- **Exploratory Data Analysis (EDA):** Correlation heatmaps, sensor trends, and failure distributions.
- **Machine Learning Models:** Logistic Regression, Random Forest, Decision Tree, XGBoost.
- **Deep Learning:** Dense Neural Network using TensorFlow/Keras.
- **PySpark Integration:** A complete scalable processing and training pipeline.
- **Web Application:** A professional Streamlit dashboard for real-time predictions and batch CSV analytics.
- **Power BI Integration:** Ready for extensive dashboard creation.

## 🛠️ Technologies Used
- **Programming:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost
- **Deep Learning:** TensorFlow, Keras
- **Big Data Processing:** PySpark
- **Visualization:** Matplotlib, Seaborn, Power BI
- **Web Application:** Streamlit

## 📂 Project Structure
```text
Predictive-Maintenance-System/
│
├── dataset/                  # Contains the generated or downloaded dataset
├── models/                   # Saved ML models, Scaler, and Encoders (Joblib/Keras)
├── screenshots/              # Auto-generated EDA charts and plots
├── powerbi/                  # Power BI guide and resources
├── notebooks/                # Jupyter notebooks for interactive analysis
├── app.py                    # Streamlit web application
├── train_model.py            # Training pipeline for ML and DL models
├── preprocess.py             # Reusable preprocessing class
├── pyspark_pipeline.py       # Distributed data pipeline using PySpark
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── predictive_maintenance.ipynb
```

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd Predictive-Maintenance-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Dataset (If not using custom dataset):**
   ```bash
   python dataset/generate_data.py
   ```

4. **Train Models:**
   ```bash
   python train_model.py
   ```
   *(This will save the best model to `models/` and screenshots to `screenshots/`)*

5. **Run Streamlit App:**
   ```bash
   streamlit run app.py
   ```

6. **Run PySpark Pipeline:**
   ```bash
   python pyspark_pipeline.py
   ```

## 📊 Models & Accuracy
The system automatically evaluates multiple algorithms:
- Random Forest
- XGBoost
- Logistic Regression
- Decision Tree
- Deep Learning (Keras Sequential API)

*(See terminal output during `python train_model.py` for exact accuracy metrics)*

## 🔮 Future Improvements
- Implement LSTM for extensive time-series forecasting.
- Integrate real-time Kafka streaming.
- Deploy to AWS/Azure for production usage.
