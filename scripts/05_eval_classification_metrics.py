import argparse
from pyspark.sql import SparkSession
from pyspark.ml.pipeline import PipelineModel
from pyspark.mllib.evaluation import MulticlassMetrics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    spark = (SparkSession.builder
             .appName("SUSY-Eval-Metrics")
             .master("local[2]")
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "64")
             .getOrCreate())

    df = spark.read.parquet("data/parquet/susy")
    if args.fraction < 1.0:
        df = df.sample(False, args.fraction, seed=args.seed)

    train, test = df.randomSplit([0.8, 0.2], seed=args.seed)

    model = PipelineModel.load(args.model_path)
    preds = model.transform(test).select("prediction", "label")

    rdd = preds.rdd.map(lambda r: (float(r["prediction"]), float(r["label"])))
    m = MulticlassMetrics(rdd)

    cm = m.confusionMatrix().toArray()
    acc = m.accuracy
    prec1 = m.precision(1.0)
    rec1 = m.recall(1.0)
    f1_1 = m.fMeasure(1.0)

    print("\n=== Evaluation Metrics ===")
    print("Model:", args.model_path)
    print("Accuracy:", acc)
    print("Precision(1):", prec1)
    print("Recall(1):", rec1)
    print("F1(1):", f1_1)
    print("Confusion Matrix [[TN, FP],[FN, TP]]:\n", cm)

    spark.stop()

if __name__ == "__main__":
    main()
