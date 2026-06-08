from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ==========================
# LOAD MODEL
# ==========================

with open("knn_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoder.pkl", "rb") as f:
    encoders = pickle.load(f)

with open("target_encoder.pkl", "rb") as f:
    target_encoder = pickle.load(f)

# ==========================
# MAPPING INDONESIA -> DATASET
# ==========================

frequency_map = {
    "Tidak Pernah": "Never",
    "Jarang": "Occasionally",
    "Kadang-kadang": "Sometimes",
    "Sering": "Often",
    "Selalu": "Always"
}

stress_map = {
    "Tidak Sama Sekali": "Not at all",
    "Sedikit": "Slightly",
    "Sedang": "Moderately",
    "Tinggi": "Significantly"
}

yesno_map = {
    "Ya": "Yes",
    "Tidak": "No"
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = {
            'assignment_delay_frequency':
            frequency_map[request.form['assignment_delay_frequency']],

            'assignment_submission_timing':
            frequency_map[request.form['assignment_submission_timing']],

            'last_minute_exam_preparation':
            yesno_map[request.form['last_minute_exam_preparation']],

            'stress_due_to_procrastination':
            stress_map[request.form['stress_due_to_procrastination']],

            'study_hours_per_week':
            float(request.form['study_hours_per_week']),

            'use_of_time_management':
            frequency_map[request.form['use_of_time_management']],

            'hours_spent_on_mobile_non_academic':
            float(request.form['hours_spent_on_mobile_non_academic']),

            'study_session_distractions':
            frequency_map[request.form['study_session_distractions']]
        }

        df = pd.DataFrame([data])

        categorical_columns = [
            'assignment_delay_frequency',
            'assignment_submission_timing',
            'last_minute_exam_preparation',
            'stress_due_to_procrastination',
            'use_of_time_management',
            'study_session_distractions'
        ]

        for col in categorical_columns:
            df[col] = encoders[col].transform(
                df[col].astype(str)
            )

        prediction = model.predict(df)

        result = target_encoder.inverse_transform(
            prediction
        )[0]

        hasil = {
            "Low": "Rendah",
            "Medium": "Sedang",
            "High": "Tinggi"
        }

        return render_template(
            "result.html",
            prediction=hasil[result]
        )

    except Exception as e:
        return f"Terjadi Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)