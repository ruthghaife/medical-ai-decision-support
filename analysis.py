"""
Medical AI Decision Support System
====================================
Precision Medicine & Healthcare Analytics Platform

Modules:
  1. Diabetes Risk Prediction  (multi-model classification + calibration)
  2. Hospital Readmission Risk (30-day readmission predictor)
  3. Feature Explainability    (permutation importance + SHAP-style analysis)
  4. Clinical Dashboard        (population health summary)
  5. Model Comparison Report

Author : Ghaife Mabu Ruth
Contact: ruthghaifemaburuth@gmail.com
TEEP Links: Feng Chia #1543 | Fu Jen Catholic #1604 | Chang Gung #956 | NTU #1496
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection   import (train_test_split, cross_val_score,
                                        StratifiedKFold, learning_curve)
from sklearn.preprocessing     import (LabelEncoder, StandardScaler,
                                        label_binarize)
from sklearn.ensemble          import (RandomForestClassifier,
                                        GradientBoostingClassifier,
                                        AdaBoostClassifier)
from sklearn.linear_model      import LogisticRegression
from sklearn.svm               import SVC
from sklearn.neighbors         import KNeighborsClassifier
from sklearn.calibration       import CalibratedClassifierCV
from sklearn.metrics           import (classification_report, confusion_matrix,
                                        roc_auc_score, roc_curve, average_precision_score,
                                        precision_recall_curve, brier_score_loss)
from sklearn.inspection        import permutation_importance
from sklearn.pipeline          import Pipeline

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(__file__)
DATA   = os.path.join(BASE, "data")
OUT    = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
NAVY   = "#1F3864"
ORANGE = "#C55A11"
TEAL   = "#2E86AB"
GREEN  = "#27AE60"
RED    = "#E74C3C"
PURPLE = "#8E44AD"
PALETTE = [NAVY, ORANGE, TEAL, GREEN, RED, PURPLE, "#F39C12", "#1ABC9C"]
sns.set_theme(style="whitegrid", font="DejaVu Sans")


# ══════════════════════════════════════════════════════════════════════════════
# 0. LOAD
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    gen = os.path.join(DATA, "generate_medical_data.py")
    for fname in ["diabetes_risk.csv", "readmission.csv"]:
        if not os.path.exists(os.path.join(DATA, fname)):
            print("[INFO] Generating medical dataset...")
            import subprocess
            subprocess.run([sys.executable, gen], check=True)
            break

    diab = pd.read_csv(os.path.join(DATA, "diabetes_risk.csv"))
    read = pd.read_csv(os.path.join(DATA, "readmission.csv"))
    print(f"[LOAD] Diabetes: {len(diab)} patients | Readmission: {len(read)} patients")
    return diab, read


# ══════════════════════════════════════════════════════════════════════════════
# 1. DIABETES RISK PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def diabetes_prediction(diab):
    print("\n[DIABETES] Training multi-model diabetes risk classifier...")

    FEATURES = ["age","bmi","glucose","blood_pressure","insulin",
                "skin_thickness","diabetes_pedigree","pregnancies"]
    X = diab[FEATURES]
    y = diab["diabetic"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    models = {
        "Random Forest":      RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42),
        "Gradient Boosting":  GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, random_state=42),
        "Logistic Regression":LogisticRegression(C=1.0, max_iter=500, random_state=42),
        "SVM (RBF)":          CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, random_state=42)),
        "K-Nearest Neighbors":KNeighborsClassifier(n_neighbors=7),
        "AdaBoost":           AdaBoostClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    for name, clf in models.items():
        needs_scale = name in ["Logistic Regression", "SVM (RBF)", "K-Nearest Neighbors"]
        Xtr = X_tr_s if needs_scale else X_train.values
        Xte = X_te_s if needs_scale else X_test.values
        clf.fit(Xtr, y_train)
        pred  = clf.predict(Xte)
        proba = clf.predict_proba(Xte)[:, 1]
        auc   = roc_auc_score(y_test, proba)
        ap    = average_precision_score(y_test, proba)
        brier = brier_score_loss(y_test, proba)
        cv    = cross_val_score(clf, Xtr, y_train, cv=5, scoring="roc_auc").mean()
        results[name] = {
            "clf": clf, "pred": pred, "proba": proba,
            "auc": auc, "ap": ap, "brier": brier, "cv": cv,
            "needs_scale": needs_scale
        }
        print(f"  {name:<24}: AUC={auc:.3f} | AP={ap:.3f} | Brier={brier:.3f} | CV={cv:.3f}")

    best_name = max(results, key=lambda k: results[k]["auc"])
    best = results[best_name]
    print(f"  → Best: {best_name}")

    # ── Figure 1: Diabetes Multi-Model Dashboard ────────────────────────────
    fig = plt.figure(figsize=(20, 16), facecolor="#F8F9FA")
    fig.suptitle("Diabetes Risk Prediction — Multi-Model AI Analysis",
                 fontsize=20, fontweight="bold", color=NAVY, y=0.99)
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ROC Curves
    ax = fig.add_subplot(gs[0, :2])
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        style = "-" if name == best_name else "--"
        ax.plot(fpr, tpr, linewidth=2 if name == best_name else 1.4,
                linestyle=style, label=f"{name} ({res['auc']:.3f})")
    ax.plot([0,1],[0,1],"k:",linewidth=1)
    ax.set_title("ROC Curves — All Models", fontweight="bold", color=NAVY)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR (Sensitivity)")
    ax.legend(fontsize=9, loc="lower right")

    # Model leaderboard bar
    ax = fig.add_subplot(gs[0, 2])
    names_sorted = sorted(results.keys(), key=lambda k: results[k]["auc"], reverse=True)
    auc_vals     = [results[k]["auc"] for k in names_sorted]
    cols         = [ORANGE if k == best_name else NAVY for k in names_sorted]
    ax.barh(names_sorted[::-1], auc_vals[::-1], color=cols[::-1], edgecolor="white")
    ax.set_xlim(0.7, 1.0)
    ax.set_title("Model AUC Leaderboard", fontweight="bold", color=NAVY)
    ax.set_xlabel("ROC-AUC")
    for i, (k, v) in enumerate(zip(names_sorted[::-1], auc_vals[::-1])):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    # Confusion matrix
    ax = fig.add_subplot(gs[1, 0])
    cm = confusion_matrix(y_test, best["pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["No Diabetes","Diabetes"],
                yticklabels=["No Diabetes","Diabetes"],
                ax=ax, cbar=False, linewidths=0.5)
    ax.set_title(f"Confusion Matrix\n({best_name})", fontweight="bold", color=NAVY)

    # Precision-Recall curve
    ax = fig.add_subplot(gs[1, 1])
    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y_test, res["proba"])
        ax.plot(rec, prec, linewidth=1.5,
                label=f"{name} (AP={res['ap']:.3f})")
    ax.set_title("Precision-Recall Curves", fontweight="bold", color=NAVY)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=7)

    # Feature importance (best model if RF/GB)
    ax = fig.add_subplot(gs[1, 2])
    rf_res = results["Random Forest"]
    rf_clf = rf_res["clf"]
    fi = pd.Series(rf_clf.feature_importances_, index=FEATURES).sort_values()
    colors_fi = [ORANGE if fi.index[-1] == f else NAVY for f in fi.index]
    fi.plot(kind="barh", ax=ax, color=colors_fi, edgecolor="white")
    ax.set_title("Feature Importance\n(Random Forest)", fontweight="bold", color=NAVY)
    ax.set_xlabel("Importance Score")

    # Glucose distribution by outcome
    ax = fig.add_subplot(gs[2, 0])
    ax.hist(diab.loc[diab["diabetic"]==0,"glucose"], bins=30,
            alpha=0.7, color=GREEN, edgecolor="white", label="No Diabetes")
    ax.hist(diab.loc[diab["diabetic"]==1,"glucose"], bins=30,
            alpha=0.7, color=RED,   edgecolor="white", label="Diabetic")
    ax.set_title("Glucose Distribution by Outcome", fontweight="bold", color=NAVY)
    ax.set_xlabel("Plasma Glucose (mg/dL)")
    ax.set_ylabel("Count")
    ax.legend()

    # BMI vs Glucose scatter
    ax = fig.add_subplot(gs[2, 1])
    sc = ax.scatter(diab["bmi"], diab["glucose"],
                    c=diab["diabetic"], cmap="RdYlGn_r",
                    alpha=0.4, s=18, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Diabetic (1=Yes)")
    ax.set_title("BMI vs Glucose (Coloured by Label)", fontweight="bold", color=NAVY)
    ax.set_xlabel("BMI")
    ax.set_ylabel("Glucose (mg/dL)")

    # Risk score histogram
    ax = fig.add_subplot(gs[2, 2])
    ax.hist(best["proba"][y_test==0], bins=25, color=GREEN, alpha=0.75,
            edgecolor="white", label="Actual: No Diabetes")
    ax.hist(best["proba"][y_test==1], bins=25, color=RED, alpha=0.75,
            edgecolor="white", label="Actual: Diabetic")
    ax.axvline(0.5, color="black", linewidth=2, linestyle="--", label="Threshold=0.5")
    ax.set_title(f"Predicted Risk Score Distribution\n({best_name})",
                 fontweight="bold", color=NAVY)
    ax.set_xlabel("P(Diabetic)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    path = os.path.join(OUT, "01_diabetes_prediction.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {path}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 2. HOSPITAL READMISSION RISK
# ══════════════════════════════════════════════════════════════════════════════
def readmission_prediction(read):
    print("\n[READMISSION] Training 30-day readmission risk model...")

    # Encode categoricals
    df = read.copy()
    for col in ["gender", "insurance", "admission_type", "a1c_change"]:
        df[col] = LabelEncoder().fit_transform(df[col])

    FEATURES = ["age","gender","insurance","admission_type","length_of_stay",
                "n_prev_admissions","n_diagnoses","n_medications","n_procedures",
                "hba1c","a1c_change"]
    X = df[FEATURES]
    y = df["readmitted_30d"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.08,
                                     max_depth=4, random_state=42)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:,1]
    pred  = clf.predict(X_test)
    auc   = roc_auc_score(y_test, proba)
    print(f"  Gradient Boosting AUC: {auc:.3f}")
    print(f"  Readmission rate: {y.mean()*100:.1f}%")
    print(f"\n{classification_report(y_test, pred, target_names=['No Readmit','Readmitted'])}")

    # Risk stratification
    risk_df = pd.DataFrame({"proba": proba, "actual": y_test.values})
    risk_df["risk_band"] = pd.cut(risk_df["proba"], bins=[0,.20,.40,.60,.80,1.0],
                                   labels=["Very Low","Low","Medium","High","Very High"])

    # Permutation importance
    result = permutation_importance(clf, X_test, y_test, n_repeats=10,
                                    random_state=42, scoring="roc_auc")
    perm_imp = pd.Series(result.importances_mean, index=FEATURES).sort_values()

    # ── Figure 2: Readmission Dashboard ────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor="#F8F9FA")
    fig.suptitle("Hospital Readmission Risk — 30-Day Prediction",
                 fontsize=18, fontweight="bold", color=NAVY)

    # ROC
    ax = axes[0,0]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color=NAVY, linewidth=2.5, label=f"GB AUC={auc:.3f}")
    ax.fill_between(fpr, tpr, alpha=0.15, color=NAVY)
    ax.plot([0,1],[0,1],"k:",linewidth=1)
    ax.set_title("ROC Curve", fontweight="bold", color=NAVY)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend()

    # Confusion matrix
    ax = axes[0,1]
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Readmit","Readmitted"],
                yticklabels=["No Readmit","Readmitted"],
                ax=ax, cbar=False, linewidths=0.5)
    ax.set_title("Confusion Matrix", fontweight="bold", color=NAVY)

    # Permutation importance
    ax = axes[0,2]
    top_cols = [ORANGE if perm_imp.index[-1] == f else NAVY for f in perm_imp.index]
    perm_imp.plot(kind="barh", ax=ax, color=top_cols, edgecolor="white")
    ax.set_title("Permutation Importance\n(ROC-AUC Drop)", fontweight="bold", color=NAVY)
    ax.set_xlabel("Mean Importance")

    # Risk band distribution
    ax = axes[1,0]
    band_counts = risk_df["risk_band"].value_counts().sort_index()
    band_colors = [GREEN, "#A8D5A2", ORANGE, RED, "#8B0000"]
    ax.bar(band_counts.index, band_counts.values, color=band_colors, edgecolor="white")
    ax.set_title("Patient Risk Stratification", fontweight="bold", color=NAVY)
    ax.set_xlabel("Risk Band")
    ax.set_ylabel("Number of Patients")
    for i, v in enumerate(band_counts.values):
        ax.text(i, v + 1, str(v), ha="center", fontweight="bold")

    # Actual readmission rate per risk band
    ax = axes[1,1]
    actual_rate = risk_df.groupby("risk_band")["actual"].mean() * 100
    ax.bar(actual_rate.index, actual_rate.values, color=band_colors, edgecolor="white")
    ax.set_title("Actual Readmission Rate per Risk Band", fontweight="bold", color=NAVY)
    ax.set_xlabel("Risk Band")
    ax.set_ylabel("Actual Readmission Rate (%)")
    for i, v in enumerate(actual_rate.values):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

    # LOS vs Readmission
    ax = axes[1,2]
    ax.boxplot([read.loc[read["readmitted_30d"]==0,"length_of_stay"].values,
                read.loc[read["readmitted_30d"]==1,"length_of_stay"].values],
               labels=["Not Readmitted","Readmitted"],
               patch_artist=True,
               boxprops=dict(facecolor=TEAL, alpha=0.7),
               medianprops=dict(color=ORANGE, linewidth=2))
    ax.set_title("Length of Stay vs Readmission", fontweight="bold", color=NAVY)
    ax.set_ylabel("Length of Stay (Days)")

    plt.tight_layout()
    path = os.path.join(OUT, "02_readmission_prediction.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. POPULATION HEALTH DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def population_health_dashboard(diab, read):
    print("\n[HEALTH] Building population health dashboard...")

    fig = plt.figure(figsize=(20, 14), facecolor="#F8F9FA")
    fig.suptitle("Population Health Dashboard — Clinical Analytics Overview",
                 fontsize=20, fontweight="bold", color=NAVY, y=0.99)
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

    # Diabetes prevalence by age bin
    ax = fig.add_subplot(gs[0, :2])
    diab["age_bin"] = pd.cut(diab["age"], bins=[19,30,40,50,60,70,80],
                             labels=["20-30","30-40","40-50","50-60","60-70","70-80"])
    prev = diab.groupby("age_bin")["diabetic"].mean() * 100
    ax.bar(prev.index, prev.values, color=PALETTE[:len(prev)], edgecolor="white")
    ax.set_title("Diabetes Prevalence by Age Group", fontweight="bold", color=NAVY)
    ax.set_ylabel("Prevalence (%)")
    ax.set_xlabel("Age Group")
    for i, v in enumerate(prev.values):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # BMI distribution
    ax = fig.add_subplot(gs[0, 2:])
    bmi_cats = pd.cut(diab["bmi"], bins=[0,18.5,25,30,35,50],
                      labels=["Underweight","Normal","Overweight","Obese I","Obese II"])
    bmi_count = bmi_cats.value_counts().sort_index()
    bmi_colors = [GREEN, TEAL, ORANGE, RED, "#8B0000"]
    wedges, texts, autotexts = ax.pie(bmi_count.values,
                                       labels=bmi_count.index,
                                       colors=bmi_colors,
                                       autopct="%1.1f%%",
                                       startangle=90)
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight("bold")
    ax.set_title("BMI Category Distribution", fontweight="bold", color=NAVY)

    # Correlation heatmap — diabetes features
    ax = fig.add_subplot(gs[1, :2])
    corr_cols = ["age","bmi","glucose","blood_pressure","insulin",
                 "skin_thickness","diabetes_pedigree","diabetic"]
    corr = diab[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, cbar_kws={"shrink": 0.8},
                linewidths=0.4, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap (Diabetes Dataset)",
                 fontweight="bold", color=NAVY)

    # Readmission by admission type
    ax = fig.add_subplot(gs[1, 2])
    rad = read.groupby("admission_type")["readmitted_30d"].mean() * 100
    ax.bar(rad.index, rad.values, color=PALETTE[:len(rad)], edgecolor="white")
    ax.set_title("Readmission Rate\nby Admission Type", fontweight="bold", color=NAVY)
    ax.set_ylabel("Readmission Rate (%)")
    for i, v in enumerate(rad.values):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontweight="bold")

    # Readmission by insurance
    ax = fig.add_subplot(gs[1, 3])
    ri = read.groupby("insurance")["readmitted_30d"].mean() * 100
    ax.bar(ri.index, ri.values, color=PALETTE[:len(ri)], edgecolor="white")
    ax.set_title("Readmission Rate\nby Insurance Type", fontweight="bold", color=NAVY)
    ax.set_ylabel("Readmission Rate (%)")
    ax.set_xticklabels(ri.index, rotation=15, ha="right", fontsize=8)

    # HbA1c vs readmission
    ax = fig.add_subplot(gs[2, :2])
    for readmit_val, label, color in [(0,"No Readmit",GREEN),(1,"Readmitted",RED)]:
        subset = read.loc[read["readmitted_30d"]==readmit_val, "hba1c"]
        ax.hist(subset, bins=25, alpha=0.7, color=color, label=label, edgecolor="white")
    ax.set_title("HbA1c Distribution by Readmission Outcome", fontweight="bold", color=NAVY)
    ax.set_xlabel("HbA1c (%)")
    ax.set_ylabel("Count")
    ax.legend()

    # Medications vs diagnoses scatter
    ax = fig.add_subplot(gs[2, 2:])
    sc = ax.scatter(read["n_diagnoses"], read["n_medications"],
                    c=read["readmitted_30d"],
                    cmap="RdYlGn_r", alpha=0.4, s=20, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Readmitted (1=Yes)")
    ax.set_title("# Diagnoses vs # Medications\n(Coloured by Readmission)", fontweight="bold", color=NAVY)
    ax.set_xlabel("Number of Diagnoses")
    ax.set_ylabel("Number of Medications")

    path = os.path.join(OUT, "03_population_health_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. LEARNING CURVE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def learning_curve_analysis(diab):
    print("\n[LEARNING CURVE] Analysing model generalisation...")

    FEATURES = ["age","bmi","glucose","blood_pressure","insulin",
                "skin_thickness","diabetes_pedigree","pregnancies"]
    X = diab[FEATURES].values
    y = diab["diabetic"].values

    models_lc = {
        "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="#F8F9FA")
    fig.suptitle("Learning Curve Analysis — Training vs Validation AUC",
                 fontsize=16, fontweight="bold", color=NAVY)

    for ax, (name, clf) in zip(axes, models_lc.items()):
        train_sizes, train_scores, val_scores = learning_curve(
            clf, X, y, cv=5, scoring="roc_auc",
            train_sizes=np.linspace(0.1, 1.0, 10), random_state=42)
        tr_mean = train_scores.mean(axis=1)
        tr_std  = train_scores.std(axis=1)
        va_mean = val_scores.mean(axis=1)
        va_std  = val_scores.std(axis=1)

        ax.plot(train_sizes, tr_mean, color=NAVY, label="Training AUC", linewidth=2)
        ax.fill_between(train_sizes, tr_mean-tr_std, tr_mean+tr_std,
                        alpha=0.15, color=NAVY)
        ax.plot(train_sizes, va_mean, color=ORANGE, label="Validation AUC", linewidth=2)
        ax.fill_between(train_sizes, va_mean-va_std, va_mean+va_std,
                        alpha=0.15, color=ORANGE)
        ax.set_title(name, fontweight="bold", color=NAVY)
        ax.set_xlabel("Training Set Size")
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.5, 1.05)
        ax.legend()

    plt.tight_layout()
    path = os.path.join(OUT, "04_learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 62)
    print("  MEDICAL AI DECISION SUPPORT SYSTEM")
    print("  Author: Ghaife Mabu Ruth | ruthghaifemaburuth@gmail.com")
    print("=" * 62)

    import subprocess
    gen_path = os.path.join(DATA, "generate_medical_data.py")
    for f in ["diabetes_risk.csv","readmission.csv"]:
        if not os.path.exists(os.path.join(DATA, f)):
            subprocess.run([sys.executable, gen_path], check=True)
            break

    diab, read = load_data()
    diabetes_prediction(diab)
    readmission_prediction(read)
    population_health_dashboard(diab, read)
    learning_curve_analysis(diab)

    print("\n" + "=" * 62)
    print("  ALL OUTPUTS SAVED → outputs/")
    print("  01_diabetes_prediction.png")
    print("  02_readmission_prediction.png")
    print("  03_population_health_dashboard.png")
    print("  04_learning_curves.png")
    print("=" * 62)
