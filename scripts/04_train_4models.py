import argparse
import os
import time
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier, LinearSVC
from pyspark.ml.evaluation import BinaryClassificationEvaluator

def build_spark(app_name: str, cores: int, driver_mem: str, shuffle_parts: int):
    return (
        SparkSession.builder
        .appName(app_name)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", str(shuffle_parts))
        .config("spark.default.parallelism", str(shuffle_parts))
        .getOrCreate()
    )

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=0.10, help="0.10, 0.25, or 1.00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--driver_mem", type=str, default="3g")
    parser.add_argument("--shuffle_parts", type=int, default=64)
    args = parser.parse_args()

    spark = build_spark(
        app_name=f"SUSY-4Models-f{args.fraction}",
        cores=args.cores,
        driver_mem=args.driver_mem,
        shuffle_parts=args.shuffle_parts
    )

    
    df = spark.read.parquet("data/parquet/susy")


    if args.fraction < 1.0:
        data = df.sample(False, args.fraction, seed=args.seed)
    else:
        data = df


    train, test = data.randomSplit([0.8, 0.2], seed=args.seed)
    train = train.cache()
    test = test.cache()

    feature_cols = [f"f{i}" for i in range(1, 19)]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    models = [
        ("lr",  LogisticRegression(featuresCol="features", labelCol="label", maxIter=30)),
        ("rf",  RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=120, maxDepth=12)),
        ("gbt", GBTClassifier(featuresCol="features", labelCol="label", maxIter=60, maxDepth=6)),
        ("svm", LinearSVC(featuresCol="features", labelCol="label", maxIter=40, regParam=0.1)),
    ]

    ensure_dir("models")
    ensure_dir("results")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_rows = []

  
    _ = train.count()
    _ = test.count()

    for name, clf in models:
        pipeline = Pipeline(stages=[assembler, scaler, clf])

        t0 = time.time()
        fitted = pipeline.fit(train)
        train_time = time.time() - t0

        t1 = time.time()
        preds = fitted.transform(test)
     
        auc = evaluator.evaluate(preds)
        test_time = time.time() - t1

        model_path = f"models/{name}_pipeline_f{args.fraction}_{run_id}"
        fitted.write().overwrite().save(model_path)

        out_rows.append((run_id, args.fraction, name, float(auc), float(train_time), float(test_time), model_path))
        print(f" {name} | fraction={args.fraction} | AUC={auc:.4f} | train_s={train_time:.1f} | test_s={test_time:.1f}")

   
    out_df = spark.createDataFrame(
        out_rows,
        ["run_id", "fraction", "model", "auc", "train_time_sec", "test_time_sec", "model_path"]
    )
    out_df.coalesce(1).write.mode("overwrite").csv(f"results/model_results_f{args.fraction}_{run_id}", header=True)

    spark.stop()

if __name__ == "__main__":
    main()
