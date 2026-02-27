from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("models/flood_pipeline.pkl")

@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["Temp"]),
            float(request.form["Humidity"]),
            float(request.form["CloudCover"]),
            float(request.form["ANNUAL"]),
            float(request.form["JanFeb"]),
            float(request.form["MarMay"]),
            float(request.form["JunSep"]),
            float(request.form["OctDec"]),
            float(request.form["avgjune"])
        ]

        final_input = np.array([features])
        prediction = model.predict(final_input)[0]
        probability = model.predict_proba(final_input)[0][1] * 100

        if prediction == 1:
            result = "⚠ HIGH FLOOD RISK"
        else:
            result = "✅ LOW FLOOD RISK"

        return render_template("result.html",
                               prediction=result,
                               probability=round(probability,2))

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)