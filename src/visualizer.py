import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import save_dashboard

def build_dashboard(df_pred, metrics, feature_importance, test_data):
    """Build 6-chart student performance prediction dashboard."""

    sns.set_style("whitegrid")

    # Chart 1: Grade distribution (G1, G2, G3)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist([df_pred['G1'], df_pred['G2'], df_pred['G3']], bins=20,
            label=['Period 1', 'Period 2', 'Final'], color=['skyblue', 'lightgreen', 'coral'], alpha=0.7)
    ax.set_xlabel('Grade')
    ax.set_ylabel('Frequency')
    ax.set_title('Grade Distribution Across Terms', fontsize=12, fontweight='bold')
    ax.legend()
    charts = {'Grade Distribution': fig}

    # Chart 2: Pass/fail pie chart
    fig, ax = plt.subplots(figsize=(8, 6))
    pass_counts = df_pred['passed'].value_counts()
    colors_pie = ['#2ecc71', '#e74c3c']
    labels_pie = ['Passed', 'Failed']
    wedges, texts, autotexts = ax.pie(pass_counts.values, labels=labels_pie, autopct='%1.1f%%',
                                        colors=colors_pie, startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax.set_title('Pass/Fail Distribution', fontsize=12, fontweight='bold')
    charts['Pass Rates'] = fig

    # Chart 3: Study time vs final grade (box plot)
    fig, ax = plt.subplots(figsize=(10, 5))
    study_groups = [df_pred[df_pred['studytime'] == i]['G3'].values for i in range(1, 5)]
    _lbls = ['<2h', '2-5h', '5-10h', '>10h']
    bp = ax.boxplot(study_groups, patch_artist=True)
    ax.set_xticks(range(1, len(_lbls) + 1))
    ax.set_xticklabels(_lbls)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.set_xlabel('Study Time Category')
    ax.set_ylabel('Final Grade')
    ax.set_title('Grade Distribution by Study Time', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    charts['Study Time vs Grade'] = fig

    # Chart 4: Absences vs final grade (scatter)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_scatter = ['red' if x == 0 else 'green' for x in df_pred['passed']]
    ax.scatter(df_pred['absences'], df_pred['G3'], alpha=0.5, s=30, c=colors_scatter)
    ax.set_xlabel('Number of Absences')
    ax.set_ylabel('Final Grade')
    ax.set_title('Absences vs Final Grade (Red=Failed, Green=Passed)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    charts['Absences Impact'] = fig

    # Chart 5: Feature importance (top 10)
    fig, ax = plt.subplots(figsize=(10, 6))
    top_feat = feature_importance.head(10)
    ax.barh(range(len(top_feat)), top_feat['importance'].values, color='teal')
    ax.set_yticks(range(len(top_feat)))
    ax.set_yticklabels(top_feat['feature'].values)
    ax.set_xlabel('Importance (Pass/Fail Prediction)')
    ax.set_title('Top 10 Predictive Features', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    charts['Feature Importance'] = fig

    # Chart 6: Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    conf_mat = np.array([
        [metrics['tn'], metrics['fp']],
        [metrics['fn'], metrics['tp']]
    ])
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Predicted Fail', 'Predicted Pass'],
                yticklabels=['Actual Fail', 'Actual Pass'],
                cbar=False)
    ax.set_title('Confusion Matrix (Pass/Fail Prediction)', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    charts['Confusion Matrix'] = fig

    # KPIs
    kpis = {
        'Grade Prediction R²': f"{metrics['grade_r2']:.3f}",
        'Pass/Fail Accuracy': f"{metrics['pass_accuracy']:.1%}",
        'AUC Score': f"{metrics['pass_auc']:.3f}",
        'Avg Grade': f"{df_pred['G3'].mean():.1f}/20",
    }

    os.makedirs('outputs', exist_ok=True)
    save_dashboard(charts, 'Student Performance Predictor', 'outputs/dashboard.html', kpis=kpis)
