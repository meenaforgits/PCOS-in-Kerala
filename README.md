# PCOS risk prediction

## Run
    pip install -r requirements.txt      # Python 3.12+
    uvicorn app:app --port 8000          # open http://localhost:8000/docs
    pytest -q

## Retrain
Download "Polycystic ovary syndrome (PCOS)" by Prasoon Kottarathil from Kaggle
(data from 10 hospitals in Kerala), then:

    python train.py PCOS_data_without_infertility.xlsx

## Models
| | Screening (questions + body measurements) | Clinical (adds ultrasound + hormones) |
|---|---|---|
| Algorithm | Random forest | Random forest |
| Cross-validation ROC AUC | 0.883 | 0.955 |
| Held-out ROC AUC (109 patients) | 0.888 | 0.936 |
| Accuracy | 83.5% | 90.8% |
| Sensitivity | 83.3% (30/36) | 83.3% (30/36) |
| Specificity | 83.6% | 94.5% |

## Method
- 541 patients. 80/20 stratified split; model chosen by repeated 5-fold CV on the 80% only.
- Imputation happens inside each fold, so test rows do not leak into training.
- Threshold set from out-of-fold predictions, aiming for 85% sensitivity.
- The saved models are refit on all 541 rows with the same recipe. The table
  describes the 80% models, not the exact saved files.
- Impossible values in the source (for example a pulse or FSH typo) are treated as missing.

## Before real patients use it
- Validate on new patients from another site. All data here is from Kerala.
- Check calibration: the score is not yet a verified probability.
- Add authentication, HTTPS, rate limits and logging that stores no personal data.
- Get clinical sign-off, ethics/consent review and check medical device rules (CDSCO in India).
- Confirm the dataset licence allows your intended use.
- A negative result does not rule out PCOS.
- Follicle counts are part of how PCOS is diagnosed, so the clinical model partly
  learns the diagnostic criteria. Do not read its score as early prediction.
