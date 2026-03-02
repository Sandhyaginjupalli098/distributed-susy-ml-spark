import argparse
from pyspark.sql import SparkSession
from pyspark.ml.pipeline import PipelineModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("SUSY-GBT-Feature-Importance")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .getOrCreate()
    )

    model = PipelineModel.load(args.model_path)

   
    gbt = model.stages[-1]

    importances = gbt.featureImportances

    rows = [(i+1, float(importances[i])) for i in range(importances.size)]
    imp_df = spark.createDataFrame(rows, ["feature_index", "importance"]) \
                  .orderBy("importance", ascending=False)

    print("\n=== Feature Importance (Top 18) ===")
    imp_df.show(18, truncate=False)


    imp_df.coalesce(1).write.mode("overwrite").csv(
        "results/gbt_feature_importance_csv",
        header=True
    )

    spark.stop()

if __name__ == "__main__":
    main()
