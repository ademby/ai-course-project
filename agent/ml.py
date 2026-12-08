"""Block 3a - Machine Learning on structured (snapshot) data: synthetic triage dataset + model comparison."""
import numpy as np, json, joblib, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score

LEVELS = ["Low", "Medium", "High", "Critical"]
SYMS = ["ChestPain", "ShortnessOfBreath", "AbdominalPain"]
FEATS = ["age", "hr", "sbp", "spo2", "temp", "rr", "ChestPain", "ShortnessOfBreath", "AbdominalPain"]

def severity_score(age, hr, sbp, spo2, temp, rr, chest, sob, abd):
    """NEWS2-inspired *synthetic* acuity score (NOT a clinical tool). Used only to label simulated patients."""
    s = 0.0
    s += 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0
    s += 3 if rr >= 25 else 2 if rr >= 21 else 3 if rr <= 8 else 0
    s += 3 if sbp <= 90 else 2 if sbp <= 100 else 1 if sbp <= 110 else 0
    s += 3 if (hr >= 131 or hr <= 40) else 2 if hr >= 111 else 1 if hr >= 91 else 0
    s += 3 if temp <= 35 else 2 if temp >= 39.1 else 1 if temp >= 38.1 else 0
    s += 2 if age >= 80 else 1 if age >= 65 else 0
    s += 2 * chest + 1.0 * sob + 0.5 * abd
    return s

def level_from_score(s): return 0 if s <= 4 else 1 if s <= 8 else 2 if s <= 13 else 3

def gen_snapshot_dataset(n=4000, seed=0, label_noise=1.0):
    rng = np.random.default_rng(seed)
    lat = rng.choice(4, size=n, p=[0.40, 0.30, 0.20, 0.10])          # latent acuity -> class imbalance
    mu = {0: (95, 74, 125, 97.5, 36.8, 16), 1: (70, 84, 114, 95.5, 37.6, 19),
          2: (110, 98, 103, 93.0, 38.2, 22), 3: (122, 118, 90, 89.5, 38.5, 25)}
    X, y = [], []
    for k in lat:
        a, h, sb, sp, t, r = mu[k]
        age = np.clip(rng.normal({0: 38, 1: 48, 2: 62, 3: 70}[k], 16), 1, 98)
        hr, sbp = rng.normal(h, 14), rng.normal(sb, 11)
        spo2, temp, rr = np.clip(rng.normal(sp, 2.2), 70, 100), rng.normal(t, 0.6), rng.normal(r, 3)
        pc = {0: .05, 1: .12, 2: .35, 3: .55}[k]
        chest, sob, abd = (rng.random() < pc, rng.random() < pc + .05, rng.random() < (.45 if k < 2 else .1))
        sc = severity_score(age, hr, sbp, spo2, temp, rr, chest, sob, abd) + rng.normal(0, label_noise)
        X.append([age, hr, sbp, spo2, temp, rr, float(chest), float(sob), float(abd)]); y.append(level_from_score(sc))
    return np.array(X), np.array(y)

def patient_row(p):
    sy = set(p.symptoms)
    return [p.age, p.hr, p.sbp, p.spo2, p.temp, p.rr] + [float(s in sy) for s in SYMS]

def model_zoo():
    return {
        "DecisionTree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=0),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=0)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
    }

def train_and_evaluate(outdir="models", seed=0):
    X, y = gen_snapshot_dataset(seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    res, best, best_f1 = {}, None, -1
    for name, m in model_zoo().items():
        m.fit(Xtr, ytr); pr = m.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pr, average="macro", zero_division=0)
        res[name] = dict(accuracy=accuracy_score(yte, pr), precision_macro=p, recall_macro=r, f1_macro=f,
                         confusion=confusion_matrix(yte, pr).tolist(),
                         recall_critical=float(((pr == 3) & (yte == 3)).sum() / max(1, (yte == 3).sum())))
        if f > best_f1: best, best_f1 = name, f
    model = model_zoo()[best]; model.fit(Xtr, ytr)
    os.makedirs(outdir, exist_ok=True)
    joblib.dump(model, f"{outdir}/ml_model.joblib")
    info = dict(best=best, class_counts=np.bincount(y).tolist(), n_train=len(ytr), n_test=len(yte), results=res)
    if best == "RandomForest":
        info["feature_importance"] = dict(zip(FEATS, model.feature_importances_.round(3).tolist()))
    json.dump(info, open(f"{outdir}/ml_report.json", "w"), indent=1)
    return info

class MLRiskModel:
    def __init__(self, path="models/ml_model.joblib"): self.m = joblib.load(path)
    def predict(self, p):
        pr = self.m.predict_proba([patient_row(p)])[0]
        i = int(np.argmax(pr)); cls = self.m.classes_[i]
        return LEVELS[int(cls)], float(pr[i]), {LEVELS[int(c)]: round(float(q), 3) for c, q in zip(self.m.classes_, pr)}
