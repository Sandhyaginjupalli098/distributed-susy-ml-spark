import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, mean, stddev, lit

OUT_DIR = "tableau/exports"

def ensure(path):
    os.makedirs(path, exist_ok=True)

def write_csv(df, name):
    path = f"{OUT_DIR}/{name}"
    (df.coalesce(1)
       .write.mode("overwrite")
       .option("header", True)
       .csv(path))
    print("Saved:", path)

spark = (SparkSession.builder
         .appName("SUSY-Tableau-Exports")
         .master("local[2]")
         .config("spark.driver.memory", "3g")
         .config("spark.sql.shuffle.partitions", "64")
         .getOrCreate())

df = spark.read.parquet("data/parquet/susy")
ensure(OUT_DIR)


class_dist = df.groupBy("label").agg(count("*").alias("count"))
write_csv(class_dist, "class_distribution")


missing_rows = []
for c in df.columns:
    missing_rows.append((c, df.filter(col(c).isNull()).count()))
missing_df = spark.createDataFrame(missing_rows, ["column", "null_count"])
write_csv(missing_df, "missing_values")


feature_cols = [c for c in df.columns if c != "label"]

mean_rows = [(c, float(df.select(mean(c)).first()[0])) for c in feature_cols]
std_rows  = [(c, float(df.select(stddev(c)).first()[0])) for c in feature_cols]

mean_df = spark.createDataFrame(mean_rows, ["feature", "value"]).withColumn("stat", lit("mean"))
std_df  = spark.createDataFrame(std_rows,  ["feature", "value"]).withColumn("stat", lit("stddev"))

feature_stats = mean_df.unionByName(std_df).select("stat", "feature", "value")
write_csv(feature_stats, "feature_stats_mean_std")

spark.stop()
print("DONE.")