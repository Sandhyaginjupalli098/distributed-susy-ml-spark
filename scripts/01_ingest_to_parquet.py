from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, DoubleType

RAW_CSV = "data/raw/SUSY.csv"
PARQUET_OUT = "data/parquet/susy"

spark = (
    SparkSession.builder
    .appName("SUSY-Ingest")
    .master("local[2]")                 
    .config("spark.driver.memory", "3g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.default.parallelism", "64")
    .getOrCreate()
)


schema = StructType(
    [StructField("label", DoubleType(), True)] +
    [StructField(f"f{i}", DoubleType(), True) for i in range(1, 19)]
)

df = spark.read.csv(RAW_CSV, schema=schema, header=False).dropna()


(df.repartition(8)
   .write.mode("overwrite")
   .parquet(PARQUET_OUT))

print(" Ingest completed")
print("Rows:", df.count())
print("Saved to:", PARQUET_OUT)

spark.stop()
