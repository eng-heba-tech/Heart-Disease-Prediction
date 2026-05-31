import pandas as pd
import numpy as np

np.random.seed(42)
n = 1500

age       = np.random.randint(20, 80, n)
bmi       = np.round(np.random.normal(28, 6, n).clip(15, 55), 1)
glucose   = np.random.randint(70, 200, n)
bp        = np.random.randint(60, 140, n)
cholesterol = np.random.randint(150, 320, n)
smoking   = np.random.choice([0,1], n, p=[0.65,0.35])
exercise  = np.random.choice([0,1,2,3], n, p=[0.2,0.35,0.3,0.15])  # 0=none,3=high
family_hx = np.random.choice([0,1], n, p=[0.7,0.3])
stress    = np.random.randint(1, 11, n)
sleep     = np.round(np.random.normal(6.5, 1.5, n).clip(3, 10), 1)

# Realistic disease probability
risk = (
    0.02 * (age - 20) +
    0.05 * (bmi - 18) +
    0.01 * (glucose - 70) +
    0.008 * (bp - 60) +
    0.003 * (cholesterol - 150) +
    5 * smoking +
    -2 * exercise +
    4 * family_hx +
    0.3 * stress +
    -0.5 * sleep
)
prob = 1 / (1 + np.exp(-0.05 * (risk - 40)))
disease = (np.random.rand(n) < prob).astype(int)

df = pd.DataFrame({
    'Patient_ID':    [f'PT-{i:04d}' for i in range(1, n+1)],
    'Age':           age,
    'BMI':           bmi,
    'Glucose':       glucose,
    'Blood_Pressure':bp,
    'Cholesterol':   cholesterol,
    'Smoking':       smoking,
    'Exercise_Level':exercise,
    'Family_History':family_hx,
    'Stress_Level':  stress,
    'Sleep_Hours':   sleep,
    'Disease':       disease,
})

df.to_csv('/home/claude/project2_healthcare/healthcare_data.csv', index=False)
print(f"Generated {n} patients | Disease rate: {disease.mean():.1%}")
print(df.describe())
