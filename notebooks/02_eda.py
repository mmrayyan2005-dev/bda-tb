# 02_eda.py - TB delivery delays: Spark SQL analysis + charts
# Usage: spark-submit 02_eda.py [clean_parquet] [charts_dir] [tables_dir]
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession

SRC    = sys.argv[1] if len(sys.argv) > 1 else "hdfs://localhost:9000/tb/clean"
CHARTS = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/bda_tb/outputs/charts")
TABLES = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/bda_tb/outputs/tables")
os.makedirs(CHARTS, exist_ok=True); os.makedirs(TABLES, exist_ok=True)

spark = SparkSession.builder.appName("TB_delay_eda").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
df = spark.read.parquet(SRC)
df.createOrReplaceTempView("tb")

def run(title, sql, name):
    print("\n=== " + title + " ===")
    res = spark.sql(sql)
    res.show(15, truncate=False)
    res.toPandas().to_csv(f"{TABLES}/{name}.csv", index=False)
    return res.toPandas()

run("1. Overview",
    """SELECT COUNT(*) AS orders, COUNT(DISTINCT country) AS countries, COUNT(DISTINCT supplier) AS suppliers,
              ROUND(AVG(delay_days),1) AS avg_delay_days, PERCENTILE_APPROX(delay_days,0.5) AS median_delay,
              ROUND(AVG(is_late),3) AS late_rate FROM tb""", "overview")

yr = run("2. Late rate and average delay by year",
    """SELECT order_year, COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate,
              ROUND(AVG(delay_days),1) AS avg_delay FROM tb GROUP BY order_year ORDER BY order_year""", "by_year")

reg = run("3. Delay by region",
    """SELECT region, COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate,
              ROUND(AVG(delay_days),1) AS avg_delay FROM tb GROUP BY region ORDER BY avg_delay DESC""", "by_region")

sup = run("4. Suppliers with at least 100 orders",
    """SELECT supplier, COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate,
              ROUND(AVG(delay_days),1) AS avg_delay FROM tb GROUP BY supplier HAVING COUNT(*) >= 100
              ORDER BY avg_delay DESC""", "by_supplier")

cty = run("5. Countries with at least 50 orders (worst late rate first)",
    """SELECT country, region, COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate,
              ROUND(AVG(delay_days),1) AS avg_delay FROM tb GROUP BY country, region HAVING COUNT(*) >= 50
              ORDER BY late_rate DESC""", "by_country")

run("6. Most-ordered products",
    """SELECT product, COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate,
              ROUND(AVG(delay_days),1) AS avg_delay, ROUND(AVG(unit_cost),3) AS avg_unit_cost
              FROM tb GROUP BY product HAVING COUNT(*) >= 100 ORDER BY orders DESC""", "by_product")

lead = run("7. Does a longer planned lead time mean more lateness?",
    """SELECT CASE WHEN planned_lead_days < 30 THEN '1) under 30 days'
                     WHEN planned_lead_days < 60 THEN '2) 30-59 days'
                     WHEN planned_lead_days < 120 THEN '3) 60-119 days'
                     WHEN planned_lead_days < 240 THEN '4) 120-239 days'
                     ELSE '5) 240+ days' END AS planned_lead_band,
              COUNT(*) AS orders, ROUND(AVG(is_late),3) AS late_rate, ROUND(AVG(delay_days),1) AS avg_delay
              FROM tb GROUP BY 1 ORDER BY 1""", "by_lead_band")

run("8. Review sentiment counts (SIMULATED reviews)",
    "SELECT review_SIMULATED AS review, COUNT(*) AS orders FROM tb GROUP BY review_SIMULATED ORDER BY orders DESC", "reviews")

# ---- Charts ----
pdf = df.select("delay_days", "is_late").toPandas()

plt.figure(figsize=(8, 4.5))
plt.hist(pdf["delay_days"].clip(-200, 400), bins=60, color="#2a6f97")
plt.axvline(0, color="red", linestyle="--", label="scheduled date")
plt.title("Delivery delay in days (negative = early; clipped at -200 and 400)")
plt.xlabel("Delay (days)"); plt.ylabel("Orders"); plt.legend(); plt.tight_layout()
plt.savefig(f"{CHARTS}/01_delay_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(8, 4.5))
plt.plot(yr["order_year"], yr["late_rate"] * 100, marker="o", color="#c1121f")
plt.title("Share of TB orders delivered late, by order year")
plt.xlabel("Order year"); plt.ylabel("Late orders (%)"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{CHARTS}/02_late_rate_by_year.png", dpi=150); plt.close()

r = reg.sort_values("avg_delay")
plt.figure(figsize=(8, 4.5))
plt.barh(r["region"], r["avg_delay"], color="#468faf")
plt.title("Average delay by region (days)"); plt.xlabel("Average delay (days)"); plt.tight_layout()
plt.savefig(f"{CHARTS}/03_delay_by_region.png", dpi=150); plt.close()

s = sup.head(10).sort_values("avg_delay")
plt.figure(figsize=(9, 5))
plt.barh([x[:35] for x in s["supplier"]], s["avg_delay"], color="#e07a5f")
plt.title("10 suppliers with the highest average delay (100+ orders)")
plt.xlabel("Average delay (days)"); plt.tight_layout()
plt.savefig(f"{CHARTS}/04_worst_suppliers.png", dpi=150); plt.close()

c = cty.head(10).sort_values("late_rate")
plt.figure(figsize=(8, 5))
plt.barh(c["country"], c["late_rate"] * 100, color="#6a4c93")
plt.title("10 countries with the highest late rate (50+ orders)")
plt.xlabel("Late orders (%)"); plt.tight_layout()
plt.savefig(f"{CHARTS}/05_worst_countries.png", dpi=150); plt.close()

plt.figure(figsize=(8, 4.5))
plt.bar(lead["planned_lead_band"], lead["late_rate"] * 100, color="#3a7d44")
plt.title("Late rate by planned lead time"); plt.ylabel("Late orders (%)")
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig(f"{CHARTS}/06_late_rate_by_lead_time.png", dpi=150); plt.close()

print("\nCharts saved in", CHARTS)
print("Tables saved in", TABLES)
spark.stop()
