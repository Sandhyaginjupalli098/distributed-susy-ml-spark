import time
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = (
    SparkSession.builder
    .appName("SUSY-LR")
    .master("local[2]")
    .config("spark.driver.memory", "3g")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

df = spark.read.parquet("data/parquet/susy")

df_small = df.sample(False, 0.10, seed=42)

feature_cols = [f"f{i}" for i in range(1, 19)]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

train, test = df_small.randomSplit([0.8, 0.2], seed=42)
train = train.cache()
test = test.cache()

lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=30)

pipeline = Pipeline(stages=[assembler, scaler, lr])

t0 = time.time()
model = pipeline.fit(train)
train_time = time.time() - t0

preds = model.transform(test)

evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc = evaluator.evaluate(preds)

print(f"LR baseline done | sample=10% | AUC={auc:.4f} | train_time_sec={train_time:.1f}")

model.write().overwrite().save("models/lr_pipeline")

spark.stop()
