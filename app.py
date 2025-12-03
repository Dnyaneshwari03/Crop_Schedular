from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import datetime
import os

app = Flask(__name__)
CORS(app)

# BASE PATH
BASE = os.path.dirname(os.path.abspath(__file__))

# Load models
model_growth = joblib.load(os.path.join(BASE, "model_growth.pkl"))
model_irrigation = joblib.load(os.path.join(BASE, "model_irrigation.pkl"))
model_fertilizer = joblib.load(os.path.join(BASE, "model_fertilizer.pkl"))

# Load encoders
enc_crop = joblib.load(os.path.join(BASE, "enc_crop.pkl"))
enc_soil = joblib.load(os.path.join(BASE, "enc_soil.pkl"))
enc_season = joblib.load(os.path.join(BASE, "enc_season.pkl"))
enc_irrigation = joblib.load(os.path.join(BASE, "enc_irrigation.pkl"))


@app.route("/predict", methods=["POST"])
def predict_schedule():
    try:
        data = request.get_json()

        # READ CORRECT FRONTEND FIELDS
        crop = data["crop"].lower()
        soil = data["soil"].lower()
        season = data["season"].lower()
        irrigation_method = data["irrigation"].lower()
        start_date = datetime.datetime.strptime(data["date"], "%Y-%m-%d")

        # ENCODING
        encoded = [
            enc_crop.transform([crop])[0],
            enc_soil.transform([soil])[0],
            enc_season.transform([season])[0],
            enc_irrigation.transform([irrigation_method])[0]
        ]

        # MODEL PREDICTION
        growth_days = int(model_growth.predict([encoded])[0])
        irrigation_gap = int(model_irrigation.predict([encoded])[0])
        fertilizer_times = int(model_fertilizer.predict([encoded])[0])

        # CALCULATE DATES
        sowing = start_date.strftime("%Y-%m-%d")
        weeding = (start_date + datetime.timedelta(days=20)).strftime("%Y-%m-%d")
        harvest = (start_date + datetime.timedelta(days=growth_days)).strftime("%Y-%m-%d")

        # IRRIGATION SCHEDULE
        irrigation_dates = []
        day = start_date
        while day <= (start_date + datetime.timedelta(days=growth_days)):
            irrigation_dates.append(day.strftime("%Y-%m-%d"))
            day += datetime.timedelta(days=irrigation_gap)

        # FERTILIZER SCHEDULE
        fertilizer_dates = []
        gap = growth_days // fertilizer_times
        for i in range(1, fertilizer_times + 1):
            fert_date = start_date + datetime.timedelta(days=i * gap)
            fertilizer_dates.append(fert_date.strftime("%Y-%m-%d"))

        return jsonify({
            "sowing": sowing,
            "weeding": weeding,
            "harvest": harvest,
            "irrigation": irrigation_dates,
            "fertilizer": fertilizer_dates
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
