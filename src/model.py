import numpy as np
import pandas as pd
from ml_utils import normalize, linear_regression, lr_predict, r_squared, rmse, logistic_regression, logit_predict, accuracy, roc_auc_approx

def train_student_models(df):
    """
    Train two models:
    1. Linear regression to predict final grade (G3)
    2. Logistic regression to predict pass/fail
    """
    # One-hot encode categorical features
    df_encoded = df.copy()
    df_encoded['sex_M'] = (df_encoded['sex'] == 'M').astype(int)
    df_encoded['schoolsup_yes'] = (df_encoded['schoolsup'] == 'yes').astype(int)
    df_encoded['famsup_yes'] = (df_encoded['famsup'] == 'yes').astype(int)
    df_encoded['internet_yes'] = (df_encoded['internet'] == 'yes').astype(int)

    feature_cols = ['age', 'studytime', 'failures', 'absences', 'famrel', 'freetime',
                    'health', 'Walc', 'G1', 'G2', 'sex_M', 'schoolsup_yes', 'famsup_yes', 'internet_yes']

    X = df_encoded[feature_cols].values
    y_grade = df_encoded['G3'].values
    y_pass = df_encoded['passed'].values

    feature_names = np.array(feature_cols)

    # Normalize
    X_norm, mean, std = normalize(X)

    # Train/test split
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    split = int(0.8 * len(X))

    X_train, X_test = X_norm[idx[:split]], X_norm[idx[split:]]
    y_grade_train, y_grade_test = y_grade[idx[:split]], y_grade[idx[split:]]
    y_pass_train, y_pass_test = y_pass[idx[:split]], y_pass[idx[split:]]

    # --- GRADE PREDICTION (Linear Regression) ---
    theta_grade = linear_regression(X_train, y_grade_train)
    y_grade_pred = lr_predict(X_test, theta_grade)
    grade_r2 = r_squared(y_grade_test, y_grade_pred)
    grade_rmse = rmse(y_grade_test, y_grade_pred)

    # --- PASS/FAIL PREDICTION (Logistic Regression) ---
    theta_pass = logistic_regression(X_train, y_pass_train, lr=0.1, epochs=1000)
    proba_pass, pred_pass = logit_predict(X_test, theta_pass)
    pass_acc = accuracy(y_pass_test, pred_pass)
    pass_auc = roc_auc_approx(y_pass_test, proba_pass)

    # Confusion matrix
    tp = ((pred_pass == 1) & (y_pass_test == 1)).sum()
    tn = ((pred_pass == 0) & (y_pass_test == 0)).sum()
    fp = ((pred_pass == 1) & (y_pass_test == 0)).sum()
    fn = ((pred_pass == 0) & (y_pass_test == 1)).sum()

    # Feature importance (from logistic regression coefficients)
    coef_importance = np.abs(theta_pass[1:])
    coef_importance = coef_importance / coef_importance.sum()

    # --- EARLY-WARNING MODEL: start-of-year information only (no G1/G2 grades) ---
    early_cols = [c for c in feature_cols if c not in ('G1', 'G2')]
    Xe, _, _ = normalize(df_encoded[early_cols].values)
    th_e = logistic_regression(Xe[idx[:split]], y_pass_train, lr=0.1, epochs=1000)
    proba_e, pred_e = logit_predict(Xe[idx[split:]], th_e)

    metrics = {
        'early_auc': roc_auc_approx(y_pass_test, proba_e),
        'early_accuracy': accuracy(y_pass_test, pred_e),
        'baseline_accuracy': max(y_pass_test.mean(), 1 - y_pass_test.mean()),
        'grade_r2': grade_r2,
        'grade_rmse': grade_rmse,
        'pass_accuracy': pass_acc,
        'pass_auc': pass_auc,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
    }

    # Add predictions to dataframe
    df_with_pred = df.copy()
    X_all_norm = (X - mean) / std
    df_with_pred['grade_pred'] = lr_predict(X_all_norm, theta_grade)
    proba_all, _ = logit_predict(X_all_norm, theta_pass)
    df_with_pred['pass_proba'] = proba_all

    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': coef_importance
    }).sort_values('importance', ascending=False)

    return metrics, df_with_pred, feature_importance, (X_test, y_pass_test, proba_pass)
