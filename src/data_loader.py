import pandas as pd
import numpy as np
import os
import requests

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-mat.csv"

def load_data():
    """
    Try to load real UCI Student Performance dataset, fall back to synthetic.
    """
    os.makedirs('data', exist_ok=True)

    # Attempt to fetch real data
    try:
        r = requests.get(UCI_URL, timeout=8)
        if r.status_code == 200:
            from io import StringIO
            df = pd.read_csv(StringIO(r.text), sep=';')
            df['passed'] = (df['G3'] >= 10).astype(int)  # Pass if final grade >= 10
            df['avg_grade'] = df[['G1', 'G2', 'G3']].mean(axis=1).round(2)
            df.to_csv('data/students.csv', index=False)
            print(f"  Loaded real UCI student data: {len(df)} students")
            return df
    except Exception as e:
        print(f"  Could not fetch UCI data ({type(e).__name__}), using synthetic")

    return _generate_synthetic(395)

def _generate_synthetic(n=500):
    """Generate realistic student performance data with real-world characteristics."""
    rng = np.random.default_rng(42)

    # Student demographics and background (realistic distribution)
    sex = rng.choice(['F', 'M'], n, p=[0.52, 0.48])
    age = rng.integers(16, 20, n)

    # Study time distribution: realistic - most study 2-5 hours (1: <2 hrs, 2: 2-5 hrs, 3: 5-10 hrs, 4: >10 hrs)
    studytime = rng.choice([1, 2, 3, 4], n, p=[0.20, 0.40, 0.30, 0.10])

    # Previous academic failures (realistic - most haven't failed)
    failures = rng.choice([0, 1, 2, 3], p=[0.72, 0.16, 0.08, 0.04], size=n)

    # Absences (most attend regularly, some chronically absent)
    absences_good = rng.integers(0, 3, int(n*0.60))          # Good attendance 0-2 absences
    absences_regular = rng.integers(3, 8, int(n*0.25))       # Regular attendance 3-7 absences
    absences_poor = rng.integers(8, 20, int(n*0.15))         # Poor attendance 8+
    absences = np.concatenate([absences_good, absences_regular, absences_poor])
    absences = absences[:n] if len(absences) >= n else np.concatenate([absences, rng.integers(0, 3, n - len(absences))])
    absences = absences.astype(int)

    # Family support (realistic: most have support)
    schoolsup = rng.choice(['yes', 'no'], n, p=[0.75, 0.25])
    famsup = rng.choice(['yes', 'no'], n, p=[0.80, 0.20])
    internet = rng.choice(['yes', 'no'], p=[0.85, 0.15], size=n)

    # Lifestyle/quality metrics (1-5 scale)
    famrel = rng.integers(2, 6, n)      # Most have good family relations
    freetime = rng.integers(1, 6, n)    # Free time varies
    health = rng.integers(3, 6, n)      # Most have good health
    Walc = rng.choice([1, 2, 3, 4, 5], n, p=[0.40, 0.30, 0.15, 0.10, 0.05])  # Most don't drink much

    # Academic performance with realistic correlations
    # Higher study time + attendance + family support -> better grades
    # Each factor has realistic impact

    base_grade = 10  # baseline

    # Study time impact: 0 hrs = -3, 2-5 hrs = 0, 5-10 hrs = +2, 10+ hrs = +3
    study_impact = np.array([
        -3 if s == 1 else (0 if s == 2 else (2 if s == 3 else 3))
        for s in studytime
    ])

    # Failures impact: -2 points per failure
    failure_impact = -2 * failures

    # Absences impact: -0.15 per absence
    absence_impact = -0.15 * absences

    # Family support impact
    famsup_impact = np.array([0.5 if f == 'yes' else 0 for f in famsup])

    # School support impact
    schoolsup_impact = np.array([0.8 if s == 'yes' else 0 for s in schoolsup])

    # Health impact
    health_impact = (health - 3) * 0.3

    # Random variation
    random_var = rng.normal(0, 1.2, n)

    # G1 (first period): initial performance
    G1 = (base_grade + study_impact + failure_impact + absence_impact +
          famsup_impact + schoolsup_impact + health_impact + random_var).clip(1, 20).round(0).astype(int)

    # G2 (second period): correlated with G1 but with some improvement/decline
    G2 = (G1 + rng.normal(0.5, 1.2, n)).clip(1, 20).round(0).astype(int)

    # G3 (final): correlated with G1, G2 with small variation
    G3 = ((G1 + G2) / 2 + rng.normal(0, 1, n)).clip(1, 20).round(0).astype(int)

    df = pd.DataFrame({
        'sex': sex,
        'age': age,
        'studytime': studytime,
        'failures': failures,
        'absences': absences,
        'schoolsup': schoolsup,
        'famsup': famsup,
        'internet': internet,
        'famrel': famrel,
        'freetime': freetime,
        'health': health,
        'Walc': Walc,
        'G1': G1,
        'G2': G2,
        'G3': G3,
    })

    df['passed'] = (df['G3'] >= 10).astype(int)
    df['avg_grade'] = df[['G1', 'G2', 'G3']].mean(axis=1).round(2)

    df.to_csv('data/students.csv', index=False)
    print(f"  Generated {n} realistic student records")
    return df
