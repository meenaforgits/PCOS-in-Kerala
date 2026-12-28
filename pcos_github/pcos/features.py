"""Single source of truth for model inputs: name -> (min, max, description)."""
import numpy as np

SCREENING = {
    "age": (18, 50, "Age in years"),
    "weight_kg": (30, 150, "Weight, kg"),
    "height_cm": (130, 200, "Height, cm"),
    "waist_in": (20, 60, "Waist, inches"),
    "hip_in": (25, 65, "Hip, inches"),
    "cycle_irregular": (0, 1, "Irregular cycle (1 = yes)"),
    "period_days": (1, 15, "Days of bleeding per cycle"),
    "weight_gain": (0, 1, "Recent weight gain"),
    "hair_growth": (0, 1, "Excess hair growth"),
    "skin_darkening": (0, 1, "Skin darkening"),
    "hair_loss": (0, 1, "Hair loss"),
    "pimples": (0, 1, "Pimples / acne"),
    "fast_food": (0, 1, "Eats fast food regularly"),
    "exercise": (0, 1, "Exercises regularly"),
}
CLINICAL = {
    **SCREENING,
    "follicles_left": (0, 40, "Follicle count, left ovary (ultrasound)"),
    "follicles_right": (0, 40, "Follicle count, right ovary (ultrasound)"),
    "endometrium_mm": (0, 25, "Endometrium thickness, mm"),
    "amh": (0, 70, "AMH, ng/mL"),
    "fsh": (0.1, 30, "FSH, mIU/mL"),
    "lh": (0.01, 90, "LH, mIU/mL"),
}
SETS = {"screening": SCREENING, "clinical": CLINICAL}


def add_derived(X):
    X = X.copy()
    X["bmi"] = X.weight_kg / (X.height_cm / 100) ** 2
    X["waist_hip_ratio"] = X.waist_in / X.hip_in
    if "lh" in X:
        X["lh_fsh_ratio"] = X.lh / X.fsh.replace(0, np.nan)
        X["follicles_total"] = X.follicles_left + X.follicles_right
    return X
