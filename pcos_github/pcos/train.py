"""Train both PCOS models.  Usage: python train.py PCOS_data_without_infertility.xlsx"""
import json, sys
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from features import SETS, add_derived

COLUMNS = {
    "age": "Age (yrs)", "weight_kg": "Weight (Kg)", "height_cm": "Height(Cm)",
    "waist_in": "Waist(inch)", "hip_in": "Hip(inch)", "cycle_irregular": "Cycle(R/I)",
    "period_days": "Cycle length(days)", "weight_gain": "Weight gain(Y/N)",
    "hair_growth": "hair growth(Y/N)", "skin_darkening": "Skin darkening (Y/N)",
    "hair_loss": "Hair loss(Y/N)", "pimples": "Pimples(Y/N)", "fast_food": "Fast food (Y/N)",
    "exercise": "Reg.Exercise(Y/N)", "follicles_left": "Follicle No. (L)",
    "follicles_right": "Follicle No. (R)", "endometrium_mm": "Endometrium (mm)",
    "amh": "AMH(ng/mL)", "fsh": "FSH(mIU/mL)", "lh": "LH(mIU/mL)",
}


def load(path):
    raw = pd.read_excel(path, sheet_name="Full_new")
    raw.columns = raw.columns.str.strip()
    y = raw["PCOS (Y/N)"].astype(int)
    X = pd.DataFrame({k: pd.to_numeric(raw[v], errors="coerce") for k, v in COLUMNS.items()})
    # Source codes: 2 = regular, 4 = irregular (a stray 5 is treated as unknown).
    X["cycle_irregular"] = X.cycle_irregular.map({2: 0, 4: 1})
    # Impossible values (typos) become missing and are imputed inside each fold.
    for name, (lo, hi, _) in SETS["clinical"].items():
        X.loc[~X[name].between(lo, hi), name] = np.nan
    return X, y


def candidates():
    def pipe(model, *extra):
        return make_pipeline(FunctionTransformer(add_derived), SimpleImputer(strategy="median"),
                             *extra, model)
    return {
        "logistic_regression": pipe(LogisticRegression(C=0.1, max_iter=5000), StandardScaler()),
        "random_forest": pipe(RandomForestClassifier(500, min_samples_leaf=3, random_state=42)),
        "gradient_boosting": pipe(HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=200, max_leaf_nodes=7, random_state=42)),
    }


def pick_threshold(y, p, target_sensitivity=0.85):
    """Highest threshold that still catches the target share of PCOS cases."""
    return float(np.quantile(p[y == 1], 1 - target_sensitivity, method="lower"))


def evaluate(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(roc_auc=roc_auc_score(y, p), accuracy=accuracy_score(y, pred),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                brier=brier_score_loss(y, p), tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def main(path):
    X, y = load(path)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1)
    oof_cv = StratifiedKFold(5, shuffle=True, random_state=2)
    report = {}
    for name, feats in SETS.items():
        Xs = X[list(feats)]
        scores = {k: cross_val_score(m, Xs.iloc[tr], y.iloc[tr], cv=cv, scoring="roc_auc")
                  for k, m in candidates().items()}
        best = max(scores, key=lambda k: scores[k].mean())

        def fit(idx):
            m = candidates()[best]
            p = cross_val_predict(m, Xs.iloc[idx], y.iloc[idx], cv=oof_cv,
                                  method="predict_proba")[:, 1]
            return m.fit(Xs.iloc[idx], y.iloc[idx]), pick_threshold(y.iloc[idx].values, p)

        model, t = fit(tr)
        test = evaluate(y.iloc[te], model.predict_proba(Xs.iloc[te])[:, 1], t)
        final, final_t = fit(np.arange(len(y)))  # shipped model uses all rows
        joblib.dump({"model": final, "threshold": final_t, "features": list(feats),
                     "sklearn": sklearn.__version__}, f"model_{name}.joblib")
        report[name] = {"chosen": best, "threshold": final_t, "test": test,
                        "cv_auc": {k: [float(v.mean()), float(v.std())] for k, v in scores.items()}}
    json.dump(report, open("metrics.json", "w"), indent=2, default=float)
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
