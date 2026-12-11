#!/usr/bin/env python3
import sys, os
sys.path.insert(0, 'src')

from data_loader import load_data
from model import train_student_models
from visualizer import build_dashboard

def main():
    print("Student Performance Predictor")
    print("=" * 50)

    print("\nLoading student data...")
    df = load_data()

    print("Training prediction models...")
    metrics, df_pred, feature_importance, test_data = train_student_models(df)

    # Print model performance
    print(f"\n  Grade Prediction (Linear Regression) :")
    print(f"    R² Score       : {metrics['grade_r2']:.4f}")
    print(f"    RMSE           : {metrics['grade_rmse']:.2f}")

    print(f"\n  Pass/Fail Prediction using period grades G1-G2 (Logistic Regression) :")
    print(f"    Accuracy       : {metrics['pass_accuracy']:.1%}  (majority-class baseline {metrics['baseline_accuracy']:.1%})")
    print(f"    AUC Score      : {metrics['pass_auc']:.3f}")

    print(f"\n  Early-warning Pass/Fail (start-of-year data only, no grades) :")
    print(f"    Accuracy       : {metrics['early_accuracy']:.1%}")
    print(f"    AUC Score      : {metrics['early_auc']:.3f}")

    print(f"\n  Cohort Analysis    :")
    print(f"    Total Students : {len(df)}")
    print(f"    Pass Rate      : {df['passed'].mean():.1%}")
    print(f"    Avg Grade      : {df['G3'].mean():.1f}/20")

    print("\nBuilding dashboard...")
    build_dashboard(df_pred, metrics, feature_importance, test_data)

    # Save predictions
    df_pred.to_csv('outputs/student_predictions.csv', index=False)
    print(f"  Student predictions → outputs/student_predictions.csv")

    print("\nDone. Open outputs/dashboard.html to view.")

if __name__ == "__main__":
    main()
