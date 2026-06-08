import pandas as pd

df = pd.read_csv("dataset.csv")

kolom = [
    'assignment_delay_frequency',
    'assignment_submission_timing',
    'last_minute_exam_preparation',
    'stress_due_to_procrastination',
    'use_of_time_management',
    'study_session_distractions'
]

for k in kolom:
    print("\n" + "="*50)
    print(k)
    print(df[k].unique())