from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = int(request.form["gender"])
        age = float(request.form["age"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        ever_married = int(request.form["ever_married"])
        work_type = int(request.form["work_type"])
        residence_type = int(request.form["Residence_type"])
        avg_glucose_level = float(request.form["avg_glucose_level"])
        bmi = float(request.form["bmi"])
        smoking_status = int(request.form["smoking_status"])

        # Scale numerical values
        scaled_values = scaler.transform([[age, avg_glucose_level, bmi]])

        age = scaled_values[0][0]
        avg_glucose_level = scaled_values[0][1]
        bmi = scaled_values[0][2]

        features = np.array([[
            gender,
            age,
            hypertension,
            heart_disease,
            ever_married,
            work_type,
            residence_type,
            avg_glucose_level,
            bmi,
            smoking_status
        ]])
        probability = model.predict_proba(features)[0][1]

        if probability < 0.30:
            result = f"✅ Low Risk ({probability*100:.2f}%)"

        elif probability < 0.70:
            result = f"⚠ Moderate Risk ({probability*100:.2f}%)"

        else:
            result = f"🚨 High Risk ({probability*100:.2f}%)"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)