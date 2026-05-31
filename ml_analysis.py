import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

PALETTE = ['#c0392b','#e74c3c','#f39c12','#27ae60','#2980b9']
plt.rcParams['figure.dpi'] = 150
sns.set_theme(style='whitegrid')

df = pd.read_csv('/home/claude/project2_healthcare/healthcare_data.csv')

# ══════════════════════════════════════════════════════
# FIGURE 1  —  EDA Dashboard
# ══════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#fdfefe')
gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35)
fig.suptitle('🏥  Healthcare Data — Exploratory Analysis Dashboard',
             fontsize=16, fontweight='bold')

features = ['Age','BMI','Glucose','Blood_Pressure','Cholesterol']
colors_d = {0:'#27ae60', 1:'#e74c3c'}
labels_d = {0:'Healthy', 1:'Disease'}

# 1 — Disease distribution
ax = fig.add_subplot(gs[0,0])
counts = df['Disease'].value_counts()
bars = ax.bar(['Healthy','Disease'], counts.values,
              color=['#27ae60','#e74c3c'], edgecolor='white', linewidth=1)
ax.set_title('Disease Distribution', fontweight='bold')
ax.set_ylabel('Number of Patients')
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
            f'{b.get_height()} ({b.get_height()/len(df)*100:.1f}%)',
            ha='center', fontsize=9)

# 2 — Age distribution by disease
ax = fig.add_subplot(gs[0,1])
for d,c in colors_d.items():
    subset = df[df['Disease']==d]['Age']
    ax.hist(subset, bins=20, alpha=0.6, color=c, label=labels_d[d], edgecolor='white')
ax.set_title('Age Distribution by Disease', fontweight='bold')
ax.set_xlabel('Age'); ax.set_ylabel('Count')
ax.legend()

# 3 — Correlation heatmap
ax = fig.add_subplot(gs[0,2])
corr = df[features+['Disease']].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn_r',
            ax=ax, mask=mask, linewidths=0.5, vmin=-1, vmax=1,
            cbar_kws={'shrink':0.8})
ax.set_title('Feature Correlation', fontweight='bold')

# 4 — BMI vs Glucose scatter
ax = fig.add_subplot(gs[1,0])
for d,c in colors_d.items():
    sub = df[df['Disease']==d]
    ax.scatter(sub['BMI'], sub['Glucose'], alpha=0.35, color=c,
               label=labels_d[d], s=15)
ax.set_title('BMI vs Glucose', fontweight='bold')
ax.set_xlabel('BMI'); ax.set_ylabel('Glucose')
ax.legend()

# 5 — Risk factors (smoking, family history)
ax = fig.add_subplot(gs[1,1])
risk_data = {
    'Smoking\n(Yes)':    df[df['Smoking']==1]['Disease'].mean()*100,
    'Smoking\n(No)':     df[df['Smoking']==0]['Disease'].mean()*100,
    'Family Hx\n(Yes)':  df[df['Family_History']==1]['Disease'].mean()*100,
    'Family Hx\n(No)':   df[df['Family_History']==0]['Disease'].mean()*100,
}
colors_r = ['#e74c3c','#27ae60','#e74c3c','#27ae60']
bars = ax.bar(list(risk_data.keys()), list(risk_data.values()),
              color=colors_r, edgecolor='white')
ax.set_title('Disease Rate by Risk Factor (%)', fontweight='bold')
ax.set_ylabel('Disease Rate (%)')
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
            f'{b.get_height():.1f}%', ha='center', fontsize=9)

# 6 — Exercise vs Disease
ax = fig.add_subplot(gs[1,2])
ex_labels = {0:'None',1:'Low',2:'Medium',3:'High'}
ex_rate = df.groupby('Exercise_Level')['Disease'].mean()*100
ax.bar([ex_labels[i] for i in ex_rate.index], ex_rate.values,
       color=['#e74c3c','#f39c12','#3498db','#27ae60'], edgecolor='white')
ax.set_title('Disease Rate by Exercise Level', fontweight='bold')
ax.set_xlabel('Exercise Level'); ax.set_ylabel('Disease Rate (%)')

plt.savefig('/home/claude/project2_healthcare/eda_dashboard.png',
            bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("EDA Dashboard saved")

# ══════════════════════════════════════════════════════
# ML MODELS
# ══════════════════════════════════════════════════════
X = df.drop(['Patient_ID','Disease'], axis=1)
y = df['Disease']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    Xtr = X_train_sc if name == 'Logistic Regression' else X_train
    Xte = X_test_sc  if name == 'Logistic Regression' else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:,1]
    cv = cross_val_score(model, Xtr, y_train, cv=5, scoring='roc_auc').mean()
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'auc': roc_auc_score(y_test, y_prob),
        'cv_auc': cv,
        'report': classification_report(y_test, y_pred, output_dict=True),
    }
    print(f"\n{name} — AUC: {results[name]['auc']:.3f} | CV AUC: {cv:.3f}")
    print(classification_report(y_test, y_pred))

# ══════════════════════════════════════════════════════
# FIGURE 2  —  ML Results Dashboard
# ══════════════════════════════════════════════════════
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))
fig2.patch.set_facecolor('#fdfefe')
fig2.suptitle('🤖  Machine Learning — Model Evaluation Dashboard',
              fontsize=15, fontweight='bold')

model_colors = ['#2980b9','#27ae60','#e74c3c']

# ROC Curves
ax = axes[0,0]
for (name, res), col in zip(results.items(), model_colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, color=col, linewidth=2.2,
            label=f"{name} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],'k--', linewidth=1)
ax.set_title('ROC Curves — All Models', fontweight='bold')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

# Model comparison bar
ax = axes[0,1]
names   = list(results.keys())
aucs    = [r['auc'] for r in results.values()]
cv_aucs = [r['cv_auc'] for r in results.values()]
x = np.arange(len(names)); w = 0.35
ax.bar(x-w/2, aucs,    w, label='Test AUC',  color='#2980b9', edgecolor='white')
ax.bar(x+w/2, cv_aucs, w, label='CV AUC',    color='#27ae60', edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=12, fontsize=9)
ax.set_title('Model AUC Comparison', fontweight='bold')
ax.set_ylabel('AUC Score'); ax.set_ylim(0.5, 1.0)
ax.legend(); ax.grid(axis='y', alpha=0.3)

# Confusion matrix — best model (Random Forest)
ax = axes[1,0]
best = 'Random Forest'
cm = confusion_matrix(y_test, results[best]['y_pred'])
disp = ConfusionMatrixDisplay(cm, display_labels=['Healthy','Disease'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix — {best}', fontweight='bold')

# Feature importance
ax = axes[1,1]
rf = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
ax.barh(imp.index, imp.values,
        color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(imp))))
ax.set_title('Feature Importance — Random Forest', fontweight='bold')
ax.set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('/home/claude/project2_healthcare/ml_results.png',
            bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close()
print("\nML Dashboard saved")
