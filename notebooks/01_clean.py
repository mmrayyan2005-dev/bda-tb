# 01_clean.py - TB delivery delay project: filter TB rows, clean, derive columns
# Usage: spark-submit 01_clean.py [raw_csv] [region_csv] [out_dir] [csv_out_dir]
import sys
from pyspark.sql import SparkSession, functions as F

RAW    = sys.argv[1] if len(sys.argv) > 1 else "hdfs://localhost:9000/tb/raw/global_fund_all.csv"
REGION = sys.argv[2] if len(sys.argv) > 2 else "hdfs://localhost:9000/tb/raw/country_region.csv"
OUT    = sys.argv[3] if len(sys.argv) > 3 else "hdfs://localhost:9000/tb/clean"
CSVOUT = sys.argv[4] if len(sys.argv) > 4 else None

spark = SparkSession.builder.appName("TB_delay_clean").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

raw = (spark.read.option("header", True).option("multiLine", True)
       .option("quote", '"').option("escape", '"').csv(RAW))
print("All rows in file:", raw.count())

# The file mixes HIV, malaria and TB. Keep TB drugs, kits and diagnostics only.
TB_PRODUCTS = [
 "Levofloxacin","Cycloserine","Pyrazinamide","PAS Sodium","Isoniazid+Rifampicin - FDC",
 "Capreomycin","TB molecular diagnostics","Ethionamide","Ethambutol",
 "TB testing consumables/test kits","Kanamycin","Moxifloxacin",
 "Ethambutol+Isoniazid+Pyrazinamide+Rifampicin (RHZE)- FDC","Isoniazid","Protionamide",
 "Streptomycin","Ethambutol+Isoniazid+Rifampicin - FDC","Isoniazid+Pyrazinamide+Rifampicin - FDC",
 "Amikacin","Clofazimine","Linezolid","Dawa-Plus 2.0","Ofloxacin","Bedaquiline","Rifampicin",
 "Imipenem+Cilastatin inj","Delamanid","Ethambutol+Isoniazid - FDC",
 "TB testing equipment (non-molecular)","Tuberculin test","Rifabutin","Terizidone",
 "Meropenem","Rifapentine","Clarithromycin"]

df = raw.filter(F.col("Product").isin(TB_PRODUCTS) | F.col("Product").startswith("TB "))
print("TB rows:", df.count())

df = (df.select(
        F.col("Primary Key").cast("long").alias("order_id"),
        F.col("Country/Territory").alias("country"),
        F.col("Supplier / Agent / Intermediary").alias("supplier"),
        F.col("Manufacturer").alias("manufacturer"),
        F.col("Product").alias("product"),
        F.col("Pack Quantity").cast("double").alias("pack_qty"),
        F.col("Pack Cost (USD)").cast("double").alias("pack_cost"),
        F.col("Nb of Suom in Pack").cast("int").alias("units_per_pack"),
        F.col("Total Product Cost (USD)").cast("double").alias("total_cost"),
        F.to_date("Purchase Order Date", "d-MMM-yy").alias("po_date"),
        F.to_date("Scheduled Delivery Date", "M/d/yy").alias("scheduled_date"),
        F.to_date("Actual Delivery Date", "d-MMM-yy").alias("actual_date")))

# Clean: need dates, cost and pack size. Rows are checked for duplicates too.
before = df.count()
df = (df.dropDuplicates(["order_id"])
        .dropna(subset=["po_date", "scheduled_date", "actual_date", "pack_cost", "units_per_pack"])
        .filter(F.col("units_per_pack") > 0)
        .fillna({"manufacturer": "Unknown"}))
print("Dropped for missing dates/cost:", before - df.count())

# Derived columns (you calculate these yourself, as the instructor asked)
df = (df.withColumn("delay_days", F.datediff("actual_date", "scheduled_date"))
        .withColumn("unit_cost", F.col("pack_cost") / F.col("units_per_pack"))
        .withColumn("planned_lead_days", F.datediff("scheduled_date", "po_date"))
        .withColumn("order_year", F.year("po_date"))
        .withColumn("order_month", F.month("po_date")))

# Extreme delays (more than 2 years either way) look like data-entry errors
n = df.count()
df = df.filter(F.abs(F.col("delay_days")) <= 730)
print("Dropped as delay outliers (>730 days):", n - df.count())
df = df.withColumn("is_late", (F.col("delay_days") > 0).cast("int"))

# SIMULATED columns (the dataset has neither) - clearly labelled
df = (df.withColumn("unit_price_SIMULATED",
                    F.round(F.col("unit_cost") * (F.lit(1.10) + F.rand(seed=42) * F.lit(0.40)), 6))
        .withColumn("review_SIMULATED",
                    F.when(F.col("delay_days") > 30, "Shipment arrived very late, patients affected")
                     .when(F.col("delay_days") > 0,  "Slightly late but acceptable")
                     .otherwise("Arrived on time, good condition")))

# Country -> region lookup (second table)
region = spark.read.option("header", True).csv(REGION)
df = df.join(F.broadcast(region), on="country", how="left").fillna({"region": "Unmatched"})

df.cache()
print("FINAL ROWS:", df.count(), "| countries:", df.select("country").distinct().count())
print("Late share:", round(df.agg(F.avg("is_late")).first()[0], 3))
df.select("country", "product", "supplier", "unit_cost", "delay_days", "is_late", "region").show(5, truncate=40)
df.groupBy("region").count().orderBy(F.desc("count")).show()

df.write.mode("overwrite").parquet(OUT)
if CSVOUT:
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(CSVOUT)
print("Saved to", OUT)
spark.stop()
