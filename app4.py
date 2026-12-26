# Step 4.8: Gradio app. Run: python app4.py log   OR   python app4.py rf
import sys, logging, traceback
import gradio as gr
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

name = sys.argv[1]                        # "log" or "rf"
logging.basicConfig(filename=f"app_{name}.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
spark = SparkSession.builder.appName("tb_app_" + name).getOrCreate()
model = PipelineModel.load(f"hdfs://localhost:9000/user/dell/tb/models/{name}_model")
choices = model.stages[0].labelsArray     # the known values of the 4 text columns

def predict(country, product, supplier, manufacturer, qty, cost, units, lead, year, month):
    logging.info("input: %s", [country, product, supplier, manufacturer, qty, cost, units, lead, year, month])
    try:
        qty, cost = float(qty), float(cost)                  # text to number
        units, lead, year, month = int(units), int(lead), int(year), int(month)
        if qty <= 0 or cost < 0 or units <= 0 or lead < 0 or not 1 <= month <= 12:
            raise ValueError("a number is out of range")
        row = {"country": country, "product": product, "supplier": supplier, "manufacturer": manufacturer,
               "pack_qty": qty, "pack_cost": cost, "units_per_pack": units,
               "total_cost": qty * cost, "unit_cost": cost / units,
               "planned_lead_days": lead, "order_year": year, "order_month": month}
        out = model.transform(spark.createDataFrame([row])).first()
        answer = "LATE" if out["prediction"] == 1 else "ON TIME"
        result = f"{answer} (chance of late: {out['probability'][1]:.0%})"
        logging.info("result: %s", result)
        return result
    except Exception as e:
        logging.error(traceback.format_exc())                # full error goes to the log file
        return f"Error: {e}"

inputs = [gr.Dropdown(list(c), value=c[0], label=t) for t, c in
          zip(["Country", "Product", "Supplier", "Manufacturer"], choices)]
inputs += [gr.Textbox(value=v, label=t) for t, v in
           [("Pack quantity", "500"), ("Pack cost USD", "50"), ("Units per pack", "100"),
            ("Planned lead days", "90"), ("Order year", "2017"), ("Order month", "6")]]
title = "Logistic regression" if name == "log" else "Random forest"
gr.Interface(predict, inputs, gr.Textbox(label="Prediction"),
             title=f"TB shipment delay: {title}", flagging_mode="never").launch()
