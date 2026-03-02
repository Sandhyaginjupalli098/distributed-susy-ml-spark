from pyspark.sql import SparkSession
from pyspark.sql.functions import count, mean, stddev

spark = (
    SparkSession.builder
    .appName("SUSY-EDA")
    .master("local[2]")
    .config("spark.driver.memory", "3g")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

df = spark.read.parquet("data/parquet/susy").cache()

print("Schema:")
df.printSchema()

print("\nClass distribution:")
df.groupBy("label").agg(count("*").alias("n")).show()

print("\nMeans (1 row):")
df.select([mean(c).alias(f"{c}_mean") for c in df.columns]).show(1, truncate=False)

print("\nStddev (1 row):")
df.select([stddev(c).alias(f"{c}_std") for c in df.columns]).show(1, truncate=False)

spark.stop()
