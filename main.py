import json
import re
import warnings
from collections import Counter

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
    average_precision_score, balanced_accuracy_score, classification_report,
    cohen_kappa_score, confusion_matrix, f1_score, log_loss, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
N_BOOTSTRAPS = 100
N_TRIALS = 25             # Bayesian optimization trials per model
N_STARTUP = 10            # random trials before the Bayesian model takes over
N_FOLDS = 5
MAX_TREES = 3000          # upper limit; early stopping picks the real number
EARLY_STOP = 150
TARGET_SCORE = 0.90
MAX_MISSING = 0.60         # drop a feature if more than 60% is missing in training

# ---------- 1. Load ----------
data = pd.read_csv("sports_training_dataset.csv")
data.columns = data.columns.str.strip()
# Treat blank strings and common placeholders as missing
text_cols = data.select_dtypes(exclude=np.number).columns
data[text_cols] = data[text_cols].apply(lambda c: c.str.strip())
data = data.replace(["", "NA", "N/A", "na", "n/a", "NaN", "null", "NULL", "?", "-"], np.nan)
target = "Previous_Injury"
data[target] = pd.to_numeric(data[target], errors="coerce")
data = data.dropna(subset=[target, "Athlete_ID"]).reset_index(drop=True)
data[target] = data[target].astype(int)
if set(data[target].unique()) != {0, 1}:
    raise ValueError("Previous_Injury must contain both 0 and 1, and nothing else.")

per_athlete = data.groupby("Athlete_ID")[target].nunique()
print("Rows:", len(data), "| Athletes:", len(per_athlete))
print("Athletes whose label changes between rows:", int((per_athlete > 1).sum()))
print("Class counts:", data[target].value_counts().to_dict())

# ---------- 2. Feature engineering ----------
def has(*cols):
    return set(cols).issubset(data.columns)

if has("Session_Duration_min", "Session_RPE"):
    data["Session_RPE_Workload"] = data["Session_Duration_min"] * data["Session_RPE"]
if has("Weight_kg", "Height_cm"):
    data["BMI"] = data["Weight_kg"] / (data["Height_cm"].replace(0, np.nan) / 100) ** 2
if has("Max_Heart_Rate_bpm", "Avg_Heart_Rate_bpm"):
    data["HR_Difference"] = data["Max_Heart_Rate_bpm"] - data["Avg_Heart_Rate_bpm"]
if has("Avg_Heart_Rate_bpm", "Resting_Heart_Rate_bpm"):
    data["HR_Reserve_Observed"] = data["Avg_Heart_Rate_bpm"] - data["Resting_Heart_Rate_bpm"]
if has("Weight_kg", "Power_output_watts"):
    data["Power_per_kg"] = data["Power_output_watts"] / data["Weight_kg"].replace(0, np.nan)
if has("Training_Intensity"):
    data["Training_Intensity_Encoded"] = (data["Training_Intensity"].astype(str).str.strip()
        .str.title().map({"Low": 1, "Moderate": 2, "High": 3, "Very High": 4}))

# ---------- 3. Remove leakage columns, split by athlete ----------
X = data.drop(columns=["Athlete_ID", target, "Injury_Type",
                       "Injury_Severity_Score", "Recovery_Stage"], errors="ignore")
X = X.replace([np.inf, -np.inf], np.nan)
y = data[target]
groups = data["Athlete_ID"]

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(outer.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train = y.iloc[train_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].to_numpy()
g_train = groups.iloc[train_idx].reset_index(drop=True)
assert set(g_train).isdisjoint(set(groups.iloc[test_idx]))

# ---------- 4. Missing value handling (rules learned from training data only) ----------
missing = pd.DataFrame({"Train_Missing": X_train.isna().sum(),
                        "Train_Percent": (X_train.isna().mean() * 100).round(2),
                        "Test_Missing": X_test.isna().sum()})
report = missing[(missing["Train_Missing"] > 0) | (missing["Test_Missing"] > 0)]
print("\n===== MISSING VALUES =====")
print(report.to_string() if len(report) else "No missing values in the features.")
missing.to_csv("Missing_Value_Report.csv", index_label="Feature")

dropped = X_train.columns[X_train.isna().mean() > MAX_MISSING].tolist()
X_train, X_test = X_train.drop(columns=dropped), X_test.drop(columns=dropped)
print("Dropped (too many missing):", dropped or "none")

# ---------- 4b. Imputation and encoding (fitted on training data only) ----------
num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              min_frequency=5))]), cat_cols),
])
train_array = preprocessor.fit_transform(X_train)
names = [f"{re.sub(r'[^A-Za-z0-9_]+', '_', str(n))}_{i}"
         for i, n in enumerate(preprocessor.get_feature_names_out())]
Xtr_all = pd.DataFrame(train_array, columns=names)
Xte_all = pd.DataFrame(preprocessor.transform(X_test), columns=names)
assert not Xtr_all.isna().any().any() and not Xte_all.isna().any().any()
print("Missing values after imputation: 0")

# ---------- 5. BSFS-SHAP (bootstraps whole athletes) ----------
rng = np.random.RandomState(SEED)
athlete_rows = list(g_train.groupby(g_train).indices.values())
top_k = max(1, int(np.ceil(len(names) * 0.40)))
count, shap_sum, valid = Counter(), Counter(), 0
for b in range(N_BOOTSTRAPS):
    picks = rng.randint(len(athlete_rows), size=len(athlete_rows))
    idx = np.concatenate([athlete_rows[i] for i in picks])
    if y_train.iloc[idx].nunique() < 2:
        continue
    m = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                          subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                          random_state=SEED + b, n_jobs=-1, tree_method="hist")
    m.fit(Xtr_all.iloc[idx], y_train.iloc[idx])
    contrib = m.get_booster().predict(xgb.DMatrix(Xtr_all.iloc[idx]), pred_contribs=True)
    importance = np.abs(contrib[:, :-1]).mean(axis=0)
    for j, value in enumerate(importance):
        shap_sum[names[j]] += float(value)
    count.update(names[j] for j in np.argsort(importance)[-top_k:])
    valid += 1

stability = pd.DataFrame({
    "Feature": names,
    "Stability_Score": [count[f] / valid for f in names],
    "Mean_SHAP": [shap_sum[f] / valid for f in names],
}).sort_values(["Stability_Score", "Mean_SHAP"], ascending=False)
selected = stability.loc[stability["Stability_Score"] >= 0.50, "Feature"].tolist()
if len(selected) < 10:
    selected = stability["Feature"].head(10).tolist()
Xtr, Xte = Xtr_all[selected], Xte_all[selected]
print("Selected features:", len(selected))

# ---------- 6. Cross-validated tuning ----------
folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                  random_state=SEED).split(Xtr, y_train, g_train))

def cross_validate(kind, params):
    oof, trees = np.zeros(len(y_train)), []
    for tr, va in folds:
        a, b = Xtr.iloc[tr], Xtr.iloc[va]
        ya, yb = y_train.iloc[tr], y_train.iloc[va]
        a, ya = SMOTE(random_state=SEED).fit_resample(a, ya)
        if kind == "xgb":
            model = xgb.XGBClassifier(**params, n_estimators=MAX_TREES,
                                      early_stopping_rounds=EARLY_STOP)
            model.fit(a, ya, eval_set=[(b, yb)], verbose=False)
            trees.append(model.best_iteration + 1)
        else:
            model = lgb.LGBMClassifier(**params, n_estimators=MAX_TREES)
            model.fit(a, ya, eval_set=[(b, yb)], eval_metric="auc",
                      callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True,
                                                    verbose=False)])
            trees.append(model.best_iteration_)
        oof[va] = model.predict_proba(b)[:, 1]
    return oof, int(np.median(trees))

def make_params(t, kind):
    common = dict(
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
        max_depth=t.suggest_int("max_depth", 2, 10),
        subsample=t.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        reg_lambda=t.suggest_float("reg_lambda", 1e-2, 30, log=True),
        random_state=SEED, n_jobs=-1)
    if kind == "xgb":
        common.update(min_child_weight=t.suggest_float("min_child_weight", 1, 20),
                      gamma=t.suggest_float("gamma", 0, 5),
                      eval_metric="auc", tree_method="hist")
    else:
        common.update(num_leaves=t.suggest_int("num_leaves", 4, 127),
                      min_child_samples=t.suggest_int("min_child_samples", 5, 80),
                      subsample_freq=1, verbosity=-1)
    return common

results = {}
for kind in ("xgb", "lgb"):
    def objective(trial, kind=kind):
        params = make_params(trial, kind)
        oof, trees = cross_validate(kind, params)
        trial.set_user_attr("params", params)
        trial.set_user_attr("trees", trees)
        return roc_auc_score(y_train, oof) - 0.05 * log_loss(y_train, oof, labels=[0, 1])

    # Bayesian optimization: Tree-structured Parzen Estimator (TPE)
    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=N_STARTUP,
                                         multivariate=True, n_ei_candidates=64)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    params = study.best_trial.user_attrs["params"]
    study.trials_dataframe().to_csv(f"{kind}_bayesian_trials.csv", index=False)
    with open(f"{kind}_best_params.json", "w") as f:
        json.dump({**params, "n_estimators": study.best_trial.user_attrs["trees"]},
                  f, indent=2)
    print(f"{kind} best parameters:", study.best_params)
    oof, trees = cross_validate(kind, params)
    cls = xgb.XGBClassifier if kind == "xgb" else lgb.LGBMClassifier
    X_bal, y_bal = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)
    print("Training classes after SMOTE:", y_bal.value_counts().to_dict())
    final = cls(**params, n_estimators=trees).fit(X_bal, y_bal)
    results[kind] = {"oof": oof, "model": final, "trees": trees, "params": params}
    print(f"{kind}: CV AUC={study.best_value:.4f}, trees={trees}")

# ---------- 7. Fusion and threshold from out-of-fold predictions ----------
alphas = np.linspace(0, 1, 101)
thresholds = np.linspace(0.05, 0.95, 181)
best_score, alpha, threshold = (-1.0, -1.0), 0.5, 0.5
for a in alphas:
    blend_oof = a * results["xgb"]["oof"] + (1 - a) * results["lgb"]["oof"]
    auc_a = roc_auc_score(y_train, blend_oof)
    t_a = max(thresholds, key=lambda t: matthews_corrcoef(y_train, blend_oof >= t))
    mcc_a = matthews_corrcoef(y_train, blend_oof >= t_a)
    if (mcc_a, auc_a) > best_score:
        best_score, alpha, threshold = (mcc_a, auc_a), float(a), float(t_a)
oof = alpha * results["xgb"]["oof"] + (1 - alpha) * results["lgb"]["oof"]

# ---------- 8. Final test (used once) ----------
prob = (alpha * results["xgb"]["model"].predict_proba(Xte)[:, 1]
        + (1 - alpha) * results["lgb"]["model"].predict_proba(Xte)[:, 1])
pred = (prob >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
metrics = {
    "Accuracy": accuracy_score(y_test, pred),
    "Precision": precision_score(y_test, pred, zero_division=0),
    "Recall": recall_score(y_test, pred, zero_division=0),
    "Specificity": tn / (tn + fp) if tn + fp else 0,
    "F1_Score": f1_score(y_test, pred, zero_division=0),
    "Balanced_Accuracy": balanced_accuracy_score(y_test, pred),
    "ROC_AUC": roc_auc_score(y_test, prob),
    "PR_AUC": average_precision_score(y_test, prob),
    "MCC": matthews_corrcoef(y_test, pred),
    "Cohen_Kappa": cohen_kappa_score(y_test, pred),
}
print("\n===== FINAL TEST RESULTS (SIMULATED DATA) =====")
for k, v in metrics.items():
    print(f"{k:20s}: {v:.4f}  {'OK' if v >= TARGET_SCORE else 'below 0.90'}")
print(f"{'Log_Loss':20s}: {log_loss(y_test, prob, labels=[0, 1]):.4f}")
print(classification_report(y_test, pred, zero_division=0))

joblib.dump({"preprocessor": preprocessor, "feature_names": names,
             "selected_features": selected, "xgboost_model": results["xgb"]["model"],
             "lightgbm_model": results["lgb"]["model"], "alpha": float(alpha),
             "threshold": float(threshold)}, "XLHE_Complete_Model.pkl")
pd.DataFrame([metrics]).to_csv("XLHE_Detailed_Metrics.csv", index=False)
stability.to_csv("BSFS_SHAP_Stability.csv", index=False)


# ---------- 10. Multi-agent athlete assessment ----------
LEVELS = ["Low", "Moderate", "High"]


def band(value, low, high):
    """Level relative to the dataset (bottom third / middle / top third)."""
    if pd.isna(value):
        return "Unknown"
    return LEVELS[0] if value <= low else LEVELS[2] if value > high else LEVELS[1]


class TrainingLoadAgent:
    def __init__(self, reference):
        weekly = self._weekly(reference)
        self.low, self.high = weekly.quantile([1 / 3, 2 / 3])

    @staticmethod
    def _weekly(d):
        return d["Session_Duration_min"] * d["Session_RPE"] * d["Training_Frequency_per_Week"]

    def assess(self, a):
        session = a["Session_Duration_min"] * a["Session_RPE"]
        weekly = self._weekly(a)
        return {"Session_Workload_AU": session, "Weekly_Workload_AU": weekly,
                "Workload_Level": band(weekly, self.low, self.high),
                "Training_Context": f"{a['Training_Session_Type']} / {a['Exercise_Type']} / "
                                    f"{a['Training_Intensity']} intensity"}


class InjuryHistoryAgent:
    def __init__(self, threshold):
        self.threshold = threshold

    def assess(self, probability):
        likely = probability >= self.threshold
        return {"XLHE_Probability": round(float(probability), 4),
                "Injury_History_Class": "Previous injury likely" if likely
                                        else "Previous injury unlikely"}


class RecoveryAgent:
    # column: +1 if a higher value suggests poorer recovery, -1 if a lower value does
    MARKERS = {"Sleep_Quality_Score": -1, "Sleep_Duration_hr": -1,
               "Muscle_Soreness_Score": 1, "Recovery_Time_hr": 1,
               "Cortisol_Level_ng_per_mL": 1, "Creatine_Kinase_U_per_L": 1}

    def __init__(self, reference):
        # the "worst quarter" cut-off for each marker
        self.cut = {c: reference[c].quantile(0.75 if s > 0 else 0.25)
                    for c, s in self.MARKERS.items()}

    def assess(self, a):
        flags, available = [], 0
        for col, sign in self.MARKERS.items():
            if pd.isna(a[col]):
                continue
            available += 1
            if (a[col] - self.cut[col]) * sign > 0:
                flags.append(col)
        if available < 4:
            status = "Unknown"
        else:
            share = len(flags) / available
            status = "Good" if share <= 0.2 else "Moderate" if share < 0.5 else "Poor"
        return {"Recovery_Status": status, "Recovery_Flags": ", ".join(flags) or "None",
                "Recovery_Measures_Available": f"{available}/{len(self.MARKERS)}"}


def risk_category(p):
    """Proposal thresholds: up to 0.30 Low, up to 0.60 Moderate, above 0.60 High."""
    return "Low" if p <= 0.30 else "Moderate" if p <= 0.60 else "High"


class RecommendationAgent:
    ADVICE = {
        "Sleep_Quality_Score": "Improve sleep quality and routine.",
        "Sleep_Duration_hr": "Allow more time for sleep.",
        "Muscle_Soreness_Score": "Monitor muscle soreness before hard sessions.",
        "Recovery_Time_hr": "Review the rest interval between sessions.",
        "Cortisol_Level_ng_per_mL": "Monitor fatigue and overall stress.",
        "Creatine_Kinase_U_per_L": "Monitor muscle recovery after intense sessions.",
    }

    def assess(self, load, injury, recovery):
        workload = load["Workload_Level"]
        status = recovery["Recovery_Status"]
        risk = risk_category(injury["XLHE_Probability"])
        positive = injury["Injury_History_Class"].endswith(" likely")
        actions = []
        if workload == "High":
            actions.append("Review training intensity.")
            if status != "Good" or risk == "High":
                actions.append("Consider appropriate workload adjustments.")
        elif "Unknown" in (workload, status):
            actions.append("Collect the missing measurements before changing the plan.")
        actions += [self.ADVICE[f] for f in recovery["Recovery_Flags"].split(", ")
                    if f in self.ADVICE]
        if positive or risk == "High":
            actions.append("Obtain professional assessment if injury symptoms are present.")
        priority = ("High" if workload == "High" and status == "Poor"
                    else "Medium" if workload == "High" or positive
                    or status in ("Poor", "Unknown") else "Routine")
        return {"Risk_Category": risk, "Review_Priority": priority,
                "Recommendation": " ".join(actions) or "Continue the current plan and monitoring."}


class CoordinationAgent:
    def __init__(self, reference, threshold):
        self.load = TrainingLoadAgent(reference)
        self.injury = InjuryHistoryAgent(threshold)
        self.recovery = RecoveryAgent(reference)
        self.recommend = RecommendationAgent()

    def assess(self, athlete, probability):
        load = self.load.assess(athlete)
        injury = self.injury.assess(probability)
        recovery = self.recovery.assess(athlete)
        advice = self.recommend.assess(load, injury, recovery)
        return {"Athlete_ID": athlete["Athlete_ID"], **load, **injury, **recovery, **advice}


# XLHE output for every row, using the fitted preprocessing and models
X_all = pd.DataFrame(preprocessor.transform(X.drop(columns=dropped)), columns=names)[selected]
all_prob = (alpha * results["xgb"]["model"].predict_proba(X_all)[:, 1]
            + (1 - alpha) * results["lgb"]["model"].predict_proba(X_all)[:, 1])

coordinator = CoordinationAgent(data.iloc[train_idx], threshold)
assessment = pd.DataFrame([coordinator.assess(row, p)
                           for (_, row), p in zip(data.iterrows(), all_prob)])
split = np.full(len(data), "train", dtype=object)
split[test_idx] = "test"
assessment.insert(1, "Data_Split", split)
assessment.to_csv("Multi_Agent_Assessment.csv", index=False)

print("\n===== MULTI-AGENT SUMMARY =====")
print(assessment["Review_Priority"].value_counts().to_string())
example = assessment.iloc[0]
print(f"\n===== INTEGRATED ASSESSMENT: {example['Athlete_ID']} =====")
for key, value in example.items():
    print(f"{key:28s}: {value}")
# ---------- 11. Step 8: final classification and personalized recommendation ----------
final_output = pd.DataFrame({
    "Athlete_ID": assessment["Athlete_ID"],
    "Data_Split": assessment["Data_Split"],
    "Training_Workload": assessment["Workload_Level"],
    "Injury_History_Prediction": np.where(all_prob >= threshold, "Positive", "Negative"),
    "Recovery_Assessment": assessment["Recovery_Status"].map(
        {"Good": "Adequate", "Moderate": "Needs review", "Poor": "Needs review",
         "Unknown": "Insufficient data"}),
    "XLHE_Probability_Percent": (all_prob * 100).round(1),
    "Risk_Category": assessment["Risk_Category"],
    "Training_Recommendation": assessment["Recommendation"],
})
final_output.to_csv("Final_Athlete_Recommendations.csv", index=False)
print("\n===== CLASSIFICATION OUTPUT =====")
print(final_output["Risk_Category"].value_counts().to_string())
print("\n===== SAMPLE ATHLETE REPORT =====")
for key, value in final_output.iloc[0].items():
    print(f"{key:28s}: {value}")
print("Note: the probability refers to PREVIOUS injury, not future injury risk.")

# ---------- 12. Step 9: baseline comparison ----------
def all_metrics(y_true, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "Specificity": tn / (tn + fp),
            "F1_Score": f1_score(y_true, pred, zero_division=0),
            "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
            "MCC": matthews_corrcoef(y_true, pred),
            "Cohen_Kappa": cohen_kappa_score(y_true, pred),
            "ROC_AUC": roc_auc_score(y_true, p),
            "PR_AUC": average_precision_score(y_true, p),
            "FPR": fp / (fp + tn), "FNR": fn / (fn + tp)}

def make_tabpfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2_5, ignore_pretraining_limits=True)

baselines = {
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=500, random_state=SEED,
                                                n_jobs=-1),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=500, random_state=SEED,
                                                    n_jobs=-1),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    "CatBoost": lambda: CatBoostClassifier(iterations=500, random_seed=SEED, verbose=False,
                                           allow_writing_files=False),
    "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=300, random_state=SEED, verbosity=-1),
    "TabPFN-2.5": make_tabpfn,
    "XGBoost": lambda: xgb.XGBClassifier(n_estimators=300, random_state=SEED,
                                         eval_metric="logloss"),
}

rows, predictions, probabilities = [], {}, {}
for name, build in baselines.items():
    print("Evaluating", name, "...")
    try:
        base_oof = np.zeros(len(y_train))
        for tr, va in folds:        # same folds and SMOTE rule as XLHE
            a, ya = SMOTE(random_state=SEED).fit_resample(Xtr.iloc[tr], y_train.iloc[tr])
            base_oof[va] = build().fit(a, ya).predict_proba(Xtr.iloc[va])[:, 1]
        base_t = max(np.linspace(0.05, 0.95, 181),
                     key=lambda t: matthews_corrcoef(y_train, base_oof >= t))
        a, ya = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)
        p = build().fit(a, ya).predict_proba(Xte)[:, 1]
        rows.append({"Model": name, **all_metrics(y_test, p, base_t)})
        predictions[name] = (p >= base_t).astype(int)
        probabilities[name] = p
    except Exception as error:
        print(f"{name} skipped: {type(error).__name__}: {str(error)[:200]}")
rows.append({"Model": "Proposed XLHE", **all_metrics(y_test, prob, threshold)})

comparison = pd.DataFrame(rows)
comparison.to_csv("Baseline_Comparison.csv", index=False)
print("\n===== MODEL COMPARISON (SIMULATED DATA) =====")
print(comparison.set_index("Model").T.round(4).to_string())
# ---------- 13. Are the differences from XLHE statistically meaningful? ----------
from scipy.stats import binomtest

xlhe_pred = (prob >= threshold).astype(int)
boot = np.random.RandomState(SEED).randint(len(y_test), size=(2000, len(y_test)))
tests = []
for name, other in predictions.items():
    only_xlhe = int(((xlhe_pred == y_test) & (other != y_test)).sum())
    only_other = int(((xlhe_pred != y_test) & (other == y_test)).sum())
    n = only_xlhe + only_other
    p_value = binomtest(only_xlhe, n, 0.5).pvalue if n else 1.0   # exact McNemar
    diff = [matthews_corrcoef(y_test[i], xlhe_pred[i])
            - matthews_corrcoef(y_test[i], other[i]) for i in boot]
    low, high = np.percentile(diff, [2.5, 97.5])
    tests.append({"Compared_With": name,
                  "MCC_Difference": matthews_corrcoef(y_test, xlhe_pred)
                                    - matthews_corrcoef(y_test, other),
                  "CI95_Low": low, "CI95_High": high, "McNemar_p": p_value,
                  "Result": "No significant difference" if p_value >= 0.05
                            else "XLHE better" if only_xlhe > only_other
                            else "XLHE worse"})
tests = pd.DataFrame(tests)
tests.to_csv("Significance_Tests.csv", index=False)
print("\n===== XLHE vs EACH MODEL =====")
print(tests.round(4).to_string(index=False))

# ---------- 14. Ablation study & Excel export of all paper tables ----------
# Table 1: Dataset Characteristics and Statistical Summary
table1 = pd.DataFrame([
    {"Parameter": "Total records", "Description": f"{len(data):,}"},
    {"Parameter": "Athlete count", "Description": f"{data['Athlete_ID'].nunique():,}"},
    {"Parameter": "Numerical features", "Description": str(len(num_cols))},
    {"Parameter": "Categorical features", "Description": str(len(cat_cols))},
    {"Parameter": "Missing values", "Description": f"{X.isna().mean().mean() * 100:.2f}%"},
    {"Parameter": "Injury records", "Description": f"{int((data[target] == 1).sum()):,}"},
    {"Parameter": "Non-injury records", "Description": f"{int((data[target] == 0).sum()):,}"},
])

# Table 2: BSFS-SHAP Feature Selection Results
selected_set = set(selected)
table2 = stability.copy()
table2["Feature_Name"] = table2["Feature"].apply(
    lambda f: re.sub(r"_\d+$", "", re.sub(r"^(num|cat)__", "", f)))
table2["Selection frequency"] = table2["Stability_Score"].apply(
    lambda s: f"{s * 100:.1f}% ({int(round(s * valid))}/{valid})")
table2["Status"] = table2["Feature"].apply(
    lambda f: "Selected" if f in selected_set else "Rejected")
table2 = table2[["Feature_Name", "Mean_SHAP", "Selection frequency",
                 "Stability_Score", "Status"]].rename(columns={
                     "Feature_Name": "Feature",
                     "Mean_SHAP": "Mean SHAP",
                     "Stability_Score": "Stability score",
                 })
table2["Mean SHAP"] = table2["Mean SHAP"].round(4)
table2["Stability score"] = table2["Stability score"].round(4)

# Table 3: Ablation Study
def _fit_ablation(feat_tr, feat_te, use_smote, mode):
    x_tr_fit, y_tr_fit = (SMOTE(random_state=SEED).fit_resample(feat_tr, y_train)
                          if use_smote else (feat_tr, y_train))
    probs = {}
    for k, cls in (("xgb", xgb.XGBClassifier), ("lgb", lgb.LGBMClassifier)):
        if mode in (k, "hybrid"):
            m = cls(**results[k]["params"], n_estimators=results[k]["trees"])
            m.fit(x_tr_fit, y_tr_fit)
            probs[k] = m.predict_proba(feat_te)[:, 1]
    if mode == "hybrid":
        return alpha * probs["xgb"] + (1 - alpha) * probs["lgb"]
    return probs[mode]

ablation_rows = []
for variant, feat_tr, feat_te, use_smote, mode in [
    ("XGBoost only (No BSFS-SHAP, No SMOTE)", Xtr_all, Xte_all, False, "xgb"),
    ("LightGBM only (No BSFS-SHAP, No SMOTE)", Xtr_all, Xte_all, False, "lgb"),
    ("XLHE without BSFS-SHAP (All Features + SMOTE)", Xtr_all, Xte_all, True, "hybrid"),
    ("XLHE without SMOTE (BSFS-SHAP only)", Xtr, Xte, False, "hybrid"),
]:
    p_var = _fit_ablation(feat_tr, feat_te, use_smote, mode)
    ablation_rows.append({"Configuration": variant, **all_metrics(y_test, p_var, threshold)})

for variant, p_var, t_var in [
    ("XGBoost only (BSFS-SHAP + SMOTE)",
     results["xgb"]["model"].predict_proba(Xte)[:, 1], threshold),
    ("LightGBM only (BSFS-SHAP + SMOTE)",
     results["lgb"]["model"].predict_proba(Xte)[:, 1], threshold),
    ("Proposed XLHE (BSFS-SHAP + SMOTE + Bayesian Fusion)", prob, threshold),
]:
    ablation_rows.append({"Configuration": variant, **all_metrics(y_test, p_var, t_var)})

table3 = pd.DataFrame(ablation_rows)[
    ["Configuration", "Accuracy", "Precision", "Recall", "Specificity",
     "F1_Score", "MCC", "ROC_AUC", "PR_AUC"]
].round(4)
table3.to_csv("Ablation_Study.csv", index=False)
print("\n===== TABLE 3: ABLATION STUDY =====")
print(table3.to_string(index=False))

# Table 4: Comparative Classification Performance
table4 = comparison[["Model", "Accuracy", "Precision", "Recall", "Specificity",
                     "F1_Score", "ROC_AUC", "PR_AUC"]].rename(columns={
                         "F1_Score": "F1-score",
                         "ROC_AUC": "ROC-AUC",
                         "PR_AUC": "PR-AUC",
                     }).round(4)

# Table 5: Multi-Agent Athlete Assessment and Personalized Training Load Management
test_rows = assessment.iloc[test_idx[:10]]
table5 = pd.DataFrame({
    "Athlete": test_rows["Athlete_ID"],
    "Training Load Agent": test_rows.apply(
        lambda r: f"{r['Workload_Level']} ({r['Weekly_Workload_AU']:.0f} AU)", axis=1),
    "Injury Assessment Agent": test_rows.apply(
        lambda r: f"{r['Injury_History_Class']} ({r['XLHE_Probability'] * 100:.1f}%)", axis=1),
    "Recovery Agent": test_rows.apply(
        lambda r: f"{r['Recovery_Status']} (Flags: {r['Recovery_Flags']})", axis=1),
    "Risk Category": test_rows["Risk_Category"],
    "Recommendation": test_rows["Recommendation"],
})

with pd.ExcelWriter("XLHE_Paper_Tables.xlsx", engine="openpyxl") as writer:
    for sheet, df in [
        ("Table1_Dataset_Summary", table1),
        ("Table2_BSFS_SHAP", table2),
        ("Table3_Ablation_Study", table3),
        ("Table4_Comparison", table4),
        ("Table5_Multi_Agent", table5),
    ]:
        df.to_excel(writer, sheet_name=sheet, index=False)
        ws = writer.sheets[sheet]
        for col in ws.columns:
            width = max(len(str(cell.value or "")) for cell in col) + 4
            ws.column_dimensions[col[0].column_letter].width = min(width, 60)

print("\nSaved all tables to XLHE_Paper_Tables.xlsx")


# ================= FIGURES =================
import os
import textwrap

from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

FIG_DIR = "XLHE_Figures"
FIG_DPI = 1000
os.makedirs(FIG_DIR, exist_ok=True)
plt.close("all")
plt.rcParams.update({
    "font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 18, "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.titlesize": 18, "axes.labelsize": 18,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
    "axes.grid": False, "mathtext.default": "regular"})
COLORS = list(plt.cm.tab10.colors) + list(plt.cm.Dark2.colors)

SHORT = {
    "Session_Duration_min": "Dur", "Session_RPE": "RPE",
    "Session_RPE_Workload": "Load", "Resting_Heart_Rate_bpm": "RHR",
    "Sleep_Duration_hr": "Sleep", "Sleep_Quality_Score": "SleepQ",
    "Muscle_Soreness_Score": "Sore", "Stress_Level_Score": "Stress",
    "Creatine_Kinase_U_per_L": "CK", "Cortisol_Level_ng_per_mL": "Cort",
    "Recovery_Time_hr": "Recov", "Power_output_watts": "Power",
    "Jump_Height_cm": "Jump", "Power_per_kg": "P/kg",
    "HR_Reserve_Observed": "HRR", "HR_Difference": "HRDiff",
    "Training_Frequency_per_Week": "Freq", "Avg_Heart_Rate_bpm": "AvgHR",
    "Max_Heart_Rate_bpm": "MaxHR", "Training_Intensity_Encoded": "Intens",
}

MODEL_SHORT = {
    "Extra Trees": "ET", "Random Forest": "RF", "SVM": "SVM",
    "CatBoost": "CatB", "LightGBM": "LGBM", "TabPFN-2.5": "TabPFN",
    "XGBoost": "XGB", "Proposed XLHE": "XLHE",
}

def short(name):
    name = re.sub(r"_\d+$", "", re.sub(r"^(num|cat)__", "", name))
    return SHORT.get(name, name.replace("_", " ")[:8])

def new_figure(number, title):
    fig, ax = plt.subplots(num=f"Fig. {number}", figsize=(10, 8), layout="constrained")
    ax.set_title(textwrap.fill(title, 55), fontsize=18, fontweight="bold", pad=12)
    return fig, ax

def save(fig, number):
    fig.savefig(os.path.join(FIG_DIR, f"Fig_{number:02d}.png"), dpi=FIG_DPI)
    print(f"Saved Fig. {number}")

def rotate(ax, labels):
    ax.set_xticks(range(len(labels)), labels, rotation=0, ha="center")

def value_bars(ax, labels, values, fmt, colors=None, vertical=False):
    bars = ax.bar(range(len(labels)), values, color=colors or COLORS[:len(labels)])
    ax.bar_label(bars, fmt=fmt, padding=3, rotation=90 if vertical else 0)
    ax.set_ylim(0, max(values) * (1.3 if vertical else 1.15))
    return bars

KEY = ["Session_Duration_min", "Session_RPE", "Resting_Heart_Rate_bpm",
       "Sleep_Duration_hr", "Muscle_Soreness_Score", "Cortisol_Level_ng_per_mL",
       "Creatine_Kinase_U_per_L", "Power_output_watts"]

# Fig. 1
fig, ax = new_figure(1, "Distribution of Athlete Training and Physiological Features")
z = (data[KEY] - data[KEY].mean()) / data[KEY].std()
boxes = ax.boxplot([z[c].dropna() for c in KEY], patch_artist=True)
for patch, color in zip(boxes["boxes"], COLORS):
    patch.set_facecolor(color)
ax.set_xticks(range(1, len(KEY) + 1), [short(c) for c in KEY], rotation=0, ha="center")
ax.set_xlabel("Feature Name")
ax.set_ylabel("Feature Value (Standardized)")
save(fig, 1)

# Fig. 2
fig, ax = new_figure(2, "Previous Injury and Non-Injury Class Distribution")
counts = data[target].value_counts().reindex([0, 1])
value_bars(ax, ["No", "Yes"], counts.values, "%d")
ax.set_xticks([0, 1], ["No Injury", "Prev. Injury"], rotation=0, ha="center")
ax.set_xlabel("Injury Class")
ax.set_ylabel("Number of Athlete Records")
save(fig, 2)

# Fig. 3
fig, ax = new_figure(3, "Training Session Workload Distribution")
freq, edges, patches = ax.hist(data["Session_RPE_Workload"].dropna(), bins=10,
                               edgecolor="black")
for patch, color in zip(patches, COLORS):
    patch.set_facecolor(color)
ax.bar_label(patches, fmt="%d", padding=3)
ax.set_ylim(0, freq.max() * 1.15)
ax.set_xlabel("Session-RPE Workload (Duration × RPE)")
ax.set_ylabel("Frequency")
save(fig, 3)

# Fig. 4
fig, ax = new_figure(4, "Training Intensity and Session-RPE Workload Analysis")
level = data["Training_Intensity"].str.strip().str.title()
order = [v for v in ["Low", "Moderate", "High", "Very High"] if (level == v).any()]
boxes = ax.boxplot([data.loc[level == v, "Session_RPE_Workload"].dropna() for v in order],
                   patch_artist=True)
for patch, color in zip(boxes["boxes"], COLORS):
    patch.set_facecolor(color)
ax.set_xticks(range(1, len(order) + 1), order)
ax.set_xlabel("Training Intensity")
ax.set_ylabel("Session-RPE Workload")
save(fig, 4)

# Fig. 5
fig, ax = new_figure(5, "Correlation Analysis of Training Load and Physiological Features")
corr = data[KEY].corr()
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
rotate(ax, [short(c) for c in KEY])
ax.set_yticks(range(len(KEY)), [short(c) for c in KEY])
for i in range(len(KEY)):
    for j in range(len(KEY)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center",
                fontsize=14, color="white" if abs(corr.iat[i, j]) > 0.6 else "black")
fig.colorbar(image, ax=ax, label="Correlation")
ax.set_xlabel("Feature Name")
ax.set_ylabel("Feature Name")
save(fig, 5)

# Fig. 6 and Fig. 7
for number, title, column, scale, ylabel, fmt in [
        (6, "SHAP-Based Feature Importance Analysis", "Mean_SHAP", 1,
         "Mean Absolute SHAP Value", "%.3f"),
        (7, "Bootstrap-Stabilized Feature Selection Frequency Using BSFS-SHAP",
         "Stability_Score", 100, "Feature Selection Frequency (%)", "%.0f")]:
    top = stability.sort_values([column, "Mean_SHAP"], ascending=False).head(10)
    fig, ax = new_figure(number, title)
    value_bars(ax, list(top["Feature"]), (top[column] * scale).values, fmt, vertical=True)
    rotate(ax, [short(f) for f in top["Feature"]])
    ax.set_xlabel("Input Features")
    ax.set_ylabel(ylabel)
    save(fig, number)

# Fig. 8: comparison sorted by Accuracy with Proposed XLHE highlighted
comp_plot = comparison.sort_values("Accuracy", ascending=True).reset_index(drop=True)
fig, ax = new_figure(8, "Comparative Performance of Baseline and Proposed Hybrid Models")
models = list(comp_plot["Model"])
shown = ["Accuracy", "Precision", "Recall", "F1_Score"]
x = np.arange(len(models))
for k, metric in enumerate(shown):
    bars = ax.bar(x + (k - 1.5) * 0.21, comp_plot[metric] * 100, 0.21,
                  label=metric.replace("_", "-"), color=COLORS[k])
    for idx, bar in enumerate(bars):
        if models[idx] == "Proposed XLHE":
            bar.set_edgecolor("black")
            bar.set_linewidth(2.0)
    ax.bar_label(bars, fmt="%.1f", rotation=90, padding=3, fontsize=16)
ax.set_ylim(0, 128)
ax.set_yticks(range(0, 101, 20))
rotate(ax, [MODEL_SHORT.get(m, m[:8]) for m in models])
ax.legend(ncol=4, loc="upper center", frameon=False, columnspacing=1)
ax.set_xlabel("Classification Models")
ax.set_ylabel("Performance Score (%)")
save(fig, 8)

# Fig. 9
fig, ax = new_figure(9, "Confusion Matrix of Proposed Hybrid XLHE")
ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=[0, 1]),
                       display_labels=["No Injury", "Previous Injury"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
save(fig, 9)

# Fig. 10 and Fig. 11
curves = {**probabilities, "Proposed XLHE": prob}
for number in (10, 11):
    title = "ROC Curve" if number == 10 else "Precision–Recall Curve"
    fig, ax = new_figure(number, f"{title} Comparison of Baseline and Hybrid Models")
    for (name, p), color in zip(curves.items(), COLORS):
        if number == 10:
            xs, ys, _ = roc_curve(y_test, p)
            score = roc_auc_score(y_test, p)
        else:
            ys, xs, _ = precision_recall_curve(y_test, p)
            score = average_precision_score(y_test, p)
        ax.plot(xs, ys, color=color, linewidth=2.5, label=f"{name} ({score:.4f})")
    if number == 10:
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
    else:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left")
    save(fig, number)

# Fig. 14: agent scores (0-100, higher = more attention needed), five test athletes
fig, ax = new_figure(14, "Individual Agent-Based Athlete Assessment Results")
chosen = test_idx[:5]
load_score = assessment["Weekly_Workload_AU"].rank(pct=True) * 100
flags = assessment["Recovery_Flags"].apply(lambda s: 0 if s == "None" else len(s.split(", ")))
available = assessment["Recovery_Measures_Available"].str.split("/").str[0].astype(int)
scores = {"Training Load Agent": load_score.values[chosen],
          "Injury-History Agent": all_prob[chosen] * 100,
          "Recovery Agent": (flags / available.replace(0, np.nan) * 100).values[chosen]}
x = np.arange(len(chosen))
for k, (name, values) in enumerate(scores.items()):
    bars = ax.bar(x + (k - 1) * 0.27, values, 0.27, label=name, color=COLORS[k + 4])
    ax.bar_label(bars, fmt="%.0f", padding=3)
ax.set_ylim(0, 150)
ax.set_yticks(range(0, 101, 20))
rotate(ax, list(assessment["Athlete_ID"].values[chosen]))
ax.legend(loc="upper center", ncol=2, frameon=False)
ax.set_xlabel("Athlete ID")
ax.set_ylabel("Assessment Score")
save(fig, 14)

# Fig. 15: share of athletes receiving each recommendation
fig, ax = new_figure(15, "Agent-Based Personalized Training Load Management Recommendations")
categories = {"Review\nIntens.": "Review training intensity",
              "Adjust\nLoad": "workload adjustments",
              "Improve\nSleep": "sleep quality|time for sleep",
              "Monitor\nSoreness": "muscle soreness",
              "Review\nRest": "rest interval",
              "Monitor\nFatigue": "fatigue and overall",
              "Monitor\nMuscles": "muscle recovery",
              "Assess\nSympt.": "professional assessment"}
share = [final_output["Training_Recommendation"].str.contains(v).mean() * 100
         for v in categories.values()]
value_bars(ax, list(categories), share, "%.1f")
rotate(ax, list(categories))
ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.set_xlabel("Recommendation Category")
ax.set_ylabel("Athletes Receiving Recommendation (%)")
save(fig, 15)

print("All figures saved in:", os.path.abspath(FIG_DIR))
plt.show()   # one separate window per figure