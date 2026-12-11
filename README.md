# Student Performance Predictor

Struggling students usually show signs well before final exams. This project predicts final grades and pass or fail outcomes from study habits, attendance and earlier results, so help can arrive earlier.

**Live case study:** https://jayd409.github.io/projects/student-performance-predictor/

## Business question
Can a school predict final grades and pass or fail outcomes, and how early can it spot students at risk?

## Approach
- Uses columns modelled on the UCI Student Performance dataset (study time, failures, absences, support, first- and second-period grades).
- Linear regression predicts the final grade (0-20); logistic regression predicts pass or fail (pass is 10 or more).
- An early-warning model repeats the pass/fail prediction without any period grades, using only start-of-year information.
- All models are trained on 80% of students and evaluated on the held-out 20%.

## Key results
- Final-grade prediction: R² 0.8829 with an RMSE of 1.08 grade points.
- Pass/fail with period grades: 94.9% accuracy (majority-class baseline 60.8%), AUC 0.988.
- Early-warning pass/fail without any grades: 86.1% accuracy, AUC 0.940.

## Data
Simulated students whose columns mirror the UCI Student Performance dataset; the records are not the UCI data. Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/student-performance-predictor.git
cd student-performance-predictor
pip install -r requirements.txt
python main.py
```

Then open `outputs/dashboard.html` in a browser.

## Outputs
- `outputs/dashboard.html`
- `outputs/student_predictions.csv`

## Project structure
```
.gitignore
main.py
requirements.txt
src/data_loader.py
src/ml_utils.py
src/model.py
src/utils.py
src/visualizer.py
```

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
