from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open("FloverSense.pkl", "rb"))

# Prediction function
def predict_flavor(age, sleep_cycle, exercise_habits, climate_zone, historical_cuisine_exposure):
    # Create dataframe with exact categories used in training
    sample = pd.DataFrame([{
        "age": float(age),
        "sleep_cycle": sleep_cycle,   # Must match training categories
        "exercise_habits": exercise_habits,  # Assuming already correct
        "climate_zone": climate_zone,
        "historical_cuisine_exposure": historical_cuisine_exposure
    }])

    prediction = model.predict(sample)[0]

    # Map prediction classes
    label_map = {
        0: "Salty",
        1: "Sweet",
        2: "Sour",
        3: "Spicy"
    }
    return label_map.get(prediction, "Unknown")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        age = request.form["age"]
        sleep_cycle = request.form["sleep_cycle"]
        exercise_habits = request.form["exercise_habits"]
        climate_zone = request.form["climate_zone"]
        historical_cuisine_exposure = request.form["historical_cuisine_exposure"]

        try:
            result = predict_flavor(age, sleep_cycle, exercise_habits, climate_zone, historical_cuisine_exposure)
            return render_template("index.html", result=result)
        except Exception as e:
            return f"Error: {str(e)}"

    return render_template("index.html", result=None)


if __name__ == "__main__":
    app.run(debug=True)
