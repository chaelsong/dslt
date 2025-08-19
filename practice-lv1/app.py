# app.py
import os
from flask import Flask, request, render_template, jsonify
from model import fit_ols

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("front.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json() or request.form
    xs_raw = data.get("x", "")
    ys_raw = data.get("y", "")

    try:
        xs = [float(s) for s in xs_raw.split(",") if s.strip() != ""]
        ys = [float(s) for s in ys_raw.split(",") if s.strip() != ""]
    except Exception as e:
        return jsonify({"error": "Could not parse x or y. Use comma-separated numbers."}), 400
    if len(xs) != len(ys):
        return jsonify({"error": "x and y must have same number of elements"}), 400
    try:
        res = fit_ols(xs, ys)
        preds = res["predict_func"](xs)
        out = {
            "slope": res["slope"],
            "intercept": res["intercept"],
            "r2": res["r2"],
            "mse": res["mse"],
            "predictions": preds
        }
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # For local testing on EC2: bind to PORT env if provided, otherwise 5000.
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
