# 03_models.py - TB delivery delays: predict delay_days (regression) and is_late (classification)
# Usage: spark-submit 03_models.py [clean_parquet] [outputs_dir]
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import RegressionEvaluator, BinaryClassificationEvaluator, MulticlassClassificationEvaluator

SRC = sys.argv[1] if len(sys.argv) > 1 else "hdfs://localhost:9000/tb/clean"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/bda_tb/outputs")
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/charts", exist_ok=True)

spark = SparkSession.builder.appName("TB_delay_models").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
df = spark.read.parquet(SRC)

# ---------- Features (never use actual_date, delay_days or the simulated review: they leak the answer) ----------
# Rare manufacturers are grouped as "Other" so the encoder stays small.
top_mfr = [r[0] for r in df.groupBy("manufacturer").count().orderBy(F.desc("count")).limit(30).collect()]
df = df.withColumn("delay_clip", F.greatest(F.lit(-100.0), F.least(F.lit(365.0), F.col("delay_days").cast("double"))))
df = (df.withColumn("manufacturer_g", F.when(F.col("manufacturer").isin(top_mfr), F.col("manufacturer")).otherwise("Other"))
        .withColumn("log_unit_cost", F.log1p(F.col("unit_cost")))
        .withColumn("log_pack_qty", F.log1p(F.coalesce(F.col("pack_qty"), F.lit(0.0)))))

cats = ["country", "product", "supplier", "manufacturer_g"]
nums = ["log_pack_qty", "log_unit_cost", "planned_lead_days", "order_month"]

stages = [StringIndexer(inputCol=c, outputCol=c + "_i", handleInvalid="keep") for c in cats]
stages.append(OneHotEncoder(inputCols=[c + "_i" for c in cats], outputCols=[c + "_v" for c in cats], handleInvalid="keep"))
stages.append(VectorAssembler(inputCols=[c + "_v" for c in cats] + nums, outputCol="features"))
prep = Pipeline(stages=stages)

# ---------- Time-based split: train on older orders, test on newer ones (no peeking at the future) ----------
train_raw = df.filter("order_year <= 2016")
test_raw  = df.filter("order_year >= 2017")
print("Train rows:", train_raw.count(), "| Test rows:", test_raw.count())
prep_model = prep.fit(train_raw)
train = prep_model.transform(train_raw).cache()
test  = prep_model.transform(test_raw).cache()

results = []

# ---------- Regression: how many days late? ----------
mean_delay = train.agg(F.avg("delay_days")).first()[0]
median_delay = train.approxQuantile("delay_days", [0.5], 0.01)[0]
reg_ev = {m: RegressionEvaluator(labelCol="delay_days", predictionCol="prediction", metricName=m) for m in ["rmse", "mae", "r2"]}

base_pred = test.withColumn("prediction", F.lit(float(median_delay)))
results.append({"task": "delay_days", "model": "Baseline (always predict train median)",
                **{m: round(e.evaluate(base_pred), 3) for m, e in reg_ev.items()}})

lr = LinearRegression(featuresCol="features", labelCol="delay_clip", regParam=1.0, elasticNetParam=0.5).fit(train)
p_lr = lr.transform(test)
results.append({"task": "delay_days", "model": "Linear Regression",
                **{m: round(e.evaluate(p_lr), 3) for m, e in reg_ev.items()}})

rfr = RandomForestRegressor(featuresCol="features", labelCol="delay_clip", numTrees=60, maxDepth=6, minInstancesPerNode=20, seed=42).fit(train)
p_rfr = rfr.transform(test)
results.append({"task": "delay_days", "model": "Random Forest Regressor",
                **{m: round(e.evaluate(p_rfr), 3) for m, e in reg_ev.items()}})

# ---------- Classification: late or not? ----------
majority = train.groupBy("is_late").count().orderBy(F.desc("count")).first()["is_late"]
auc_ev = BinaryClassificationEvaluator(labelCol="is_late", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
acc_ev = MulticlassClassificationEvaluator(labelCol="is_late", predictionCol="prediction", metricName="accuracy")
f1_ev  = MulticlassClassificationEvaluator(labelCol="is_late", predictionCol="prediction", metricName="f1")

base_c = test.withColumn("prediction", F.lit(float(majority)))
results.append({"task": "is_late", "model": "Baseline (always predict majority class)",
                "accuracy": round(acc_ev.evaluate(base_c), 3), "f1": round(f1_ev.evaluate(base_c), 3), "auc": 0.5})

lg = LogisticRegression(featuresCol="features", labelCol="is_late", maxIter=100, regParam=0.01).fit(train)
p_lg = lg.transform(test)
results.append({"task": "is_late", "model": "Logistic Regression",
                "accuracy": round(acc_ev.evaluate(p_lg), 3), "f1": round(f1_ev.evaluate(p_lg), 3), "auc": round(auc_ev.evaluate(p_lg), 3)})

rfc = RandomForestClassifier(featuresCol="features", labelCol="is_late", numTrees=60, maxDepth=8, seed=42).fit(train)
p_rfc = rfc.transform(test)
results.append({"task": "is_late", "model": "Random Forest Classifier",
                "accuracy": round(acc_ev.evaluate(p_rfc), 3), "f1": round(f1_ev.evaluate(p_rfc), 3), "auc": round(auc_ev.evaluate(p_rfc), 3)})

res = pd.DataFrame(results)
print("\n=== MODEL RESULTS (test set = orders placed 2017-2018) ===")
print(res.to_string(index=False))
res.to_csv(f"{OUT}/tables/model_results.csv", index=False)

# ---------- Which features matter most (Random Forest classifier) ----------
attrs = p_rfc.schema["features"].metadata["ml_attr"]["attrs"]
names = [a["name"] for k in attrs for a in attrs[k]]
imp = pd.DataFrame({"feature": names, "importance": rfc.featureImportances.toArray()})
imp["feature"] = imp["feature"].str.replace("_v_", ": ", regex=False)
imp = imp.sort_values("importance", ascending=False).head(15)
print("\n=== TOP 15 FEATURES (is_late) ===")
print(imp.to_string(index=False))
imp.to_csv(f"{OUT}/tables/feature_importance.csv", index=False)

plt.figure(figsize=(9, 5.5))
i2 = imp.sort_values("importance")
plt.barh([x[:40] for x in i2["feature"]], i2["importance"], color="#2a6f97")
plt.title("What drives late delivery? Top features (Random Forest)")
plt.xlabel("Importance"); plt.tight_layout()
plt.savefig(f"{OUT}/charts/07_feature_importance.png", dpi=150); plt.close()

# ---------- Predicted vs actual (regression) ----------
samp = p_rfr.select("delay_days", "prediction").sample(0.3, seed=1).toPandas()
plt.figure(figsize=(6.5, 6))
plt.scatter(samp["delay_days"].clip(-200, 400), samp["prediction"], s=6, alpha=.35, color="#c1121f")
plt.plot([-200, 400], [-200, 400], color="black", linestyle="--", label="perfect prediction")
plt.title("Predicted vs actual delay (test set)"); plt.xlabel("Actual delay (days)"); plt.ylabel("Predicted delay (days)")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/charts/08_predicted_vs_actual.png", dpi=150); plt.close()

# ---------- Save test predictions for Power BI / BigQuery ----------
from pyspark.ml.functions import vector_to_array
pred = (p_rfc.select("order_id", "country", "region", "product", "supplier", "order_year", "planned_lead_days",
                     "delay_days", "is_late", F.col("prediction").alias("predicted_late"),
                     vector_to_array("probability")[1].alias("prob_late"))
        .join(p_rfr.select("order_id", F.round("prediction", 1).alias("predicted_delay_days")), on="order_id"))
pred.coalesce(1).write.mode("overwrite").option("header", True).csv(f"file://{OUT}/predictions_csv")
print("\nPredictions saved:", pred.count(), "test rows")
spark.stop()
