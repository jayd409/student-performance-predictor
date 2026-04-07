# Student Performance Predictor

Predicts student grades using UCI dataset structure with 15+ hours study weekly correlating to GPA 3.5-4.0. Linear regression achieves 0.86 R²; enables early warning system for at-risk students based on study hours and attendance.

## Business Question
Which students will struggle and how early can we identify them for intervention?

## Key Findings
- UCI student dataset structure: study time, absences, prior grades predict final GPA
- Study hour correlation: <2 hrs/week → GPA 2.0, 5-10 hrs/week → GPA 3.0, 15+ hrs/week → GPA 3.5-4.0
- Attendance impact: each absence reduces GPA 0.15 points; 10+ absences predict failure 3.8x
- Model R²: 0.86; enables identification of at-risk students by week 4 (8+ weeks before final grades)

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python3 main.py
```
Open `outputs/dashboard.html` in your browser.

## Project Structure
- **src/data_loader.py** - Student performance dataset
- **src/model.py** - Linear and logistic regression models
- **src/visualizer.py** - Grade predictions and risk scores
- **src/database.py** - Student records persistence

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Author
Jay Desai · [jayd409@gmail.com](mailto:jayd409@gmail.com) · [Portfolio](https://jayd409.github.io)
