import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("dataset.csv")

# =========================
# BERSIHKAN DATA
# =========================

df.fillna("Unknown", inplace=True)

# =========================
# MEMBUAT TARGET
# =========================

def create_label(row):

    score = 0

    # assignment delay

    if row['assignment_delay_frequency'] == 'Always':
        score += 3
    elif row['assignment_delay_frequency'] == 'Often':
        score += 2
    elif row['assignment_delay_frequency'] == 'Sometimes':
        score += 1

    # stress

    if row['stress_due_to_procrastination'] == 'Significantly':
        score += 3
    elif row['stress_due_to_procrastination'] == 'Moderately':
        score += 2
    elif row['stress_due_to_procrastination'] == 'Slightly':
        score += 1

    # time management

    if row['use_of_time_management'] == 'Never':
        score += 3
    elif row['use_of_time_management'] == 'Occasionally':
        score += 2
    elif row['use_of_time_management'] == 'Sometimes':
        score += 1

    if score >= 7:
        return "High"

    elif score >= 4:
        return "Medium"

    else:
        return "Low"


df["procrastination_level"] = df.apply(
    create_label,
    axis=1
)

# =========================
# FITUR
# =========================

features = [

    'assignment_delay_frequency',
    'assignment_submission_timing',
    'last_minute_exam_preparation',
    'stress_due_to_procrastination',
    'study_hours_per_week',
    'use_of_time_management',
    'hours_spent_on_mobile_non_academic',
    'study_session_distractions'

]

X = df[features].copy()

y = df["procrastination_level"]

# =========================
# KOLOM KATEGORI
# =========================

categorical_columns = [

    'assignment_delay_frequency',
    'assignment_submission_timing',
    'last_minute_exam_preparation',
    'stress_due_to_procrastination',
    'use_of_time_management',
    'study_session_distractions'

]

encoders = {}

for col in categorical_columns:

    le = LabelEncoder()

    X[col] = le.fit_transform(
        X[col].astype(str)
    )

    encoders[col] = le

# =========================
# KOLOM NUMERIK
# =========================

X['study_hours_per_week'] = pd.to_numeric(
    X['study_hours_per_week'],
    errors='coerce'
)

X['hours_spent_on_mobile_non_academic'] = pd.to_numeric(
    X['hours_spent_on_mobile_non_academic'],
    errors='coerce'
)

X.fillna(0, inplace=True)

# =========================
# TARGET ENCODER
# =========================

target_encoder = LabelEncoder()

y = target_encoder.fit_transform(y)

# =========================
# SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# MODEL KNN
# =========================

model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(
    X_train,
    y_train
)

# =========================
# EVALUASI
# =========================

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    f"\nAkurasi Model : {accuracy * 100:.2f}%"
)

# =========================
# SIMPAN MODEL
# =========================

with open("knn_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoder.pkl", "wb") as f:
    pickle.dump(encoders, f)

with open("target_encoder.pkl", "wb") as f:
    pickle.dump(target_encoder, f)

print("Model berhasil disimpan.")