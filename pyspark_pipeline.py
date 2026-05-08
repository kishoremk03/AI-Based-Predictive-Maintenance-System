from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline

def run_pyspark_pipeline(data_path="dataset/predictive_maintenance.csv"):
    print("Initializing PySpark Session...")
    spark = SparkSession.builder \
        .appName("PredictiveMaintenance") \
        .getOrCreate()
        
    print("Loading data...")
    try:
        df = spark.read.csv(data_path, header=True, inferSchema=True)
    except Exception as e:
        print("Dataset not found. Please generate the dataset first using dataset/generate_data.py")
        return

    print("Data Schema:")
    df.printSchema()

    # Basic Data Cleaning
    if "UDI" in df.columns:
        df = df.drop("UDI", "Product ID")
    df = df.dropna()
    
    # Feature Engineering
    df = df.withColumn("Temp_Diff", col("Process temperature [K]") - col("Air temperature [K]"))
    df = df.withColumn("Power", col("Rotational speed [rpm]") * col("Torque [Nm]"))
    
    # Label Encoding for Type
    indexer = StringIndexer(inputCol="Type", outputCol="TypeIndex")
    
    # Vector Assembler
    feature_cols = ["TypeIndex", "Air temperature [K]", "Process temperature [K]", 
                   "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", 
                   "Temp_Diff", "Power"]
                   
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="rawFeatures")
    
    # Scaler
    scaler = StandardScaler(inputCol="rawFeatures", outputCol="features", withStd=True, withMean=True)
    
    # Model
    rf = RandomForestClassifier(labelCol="Machine failure", featuresCol="features", numTrees=50)
    
    # Pipeline
    pipeline = Pipeline(stages=[indexer, assembler, scaler, rf])
    
    # Train-test split
    train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)
    
    print("Training Random Forest model with PySpark...")
    model = pipeline.fit(train_data)
    
    # Predictions
    predictions = model.transform(test_data)
    
    # Evaluate
    correct = predictions.filter(predictions["Machine failure"] == predictions["prediction"]).count()
    total = predictions.count()
    accuracy = correct / total
    
    print(f"\n================================")
    print(f"PySpark Pipeline Test Accuracy: {accuracy:.4f}")
    print(f"================================\n")
    
    spark.stop()

if __name__ == "__main__":
    run_pyspark_pipeline()
