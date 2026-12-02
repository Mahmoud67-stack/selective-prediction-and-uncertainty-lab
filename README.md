# Selective Prediction and Uncertainty Lab

Compare an uncalibrated random forest with sigmoid-calibrated probabilities on a seeded
three-class synthetic problem. Probability calibration uses folds inside the training set.
A separate calibration split fits the conformal cutoff. Clean and noisy test inputs share
the same labels and are evaluated using the same model and cutoff.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python lab.py --output report --seed 42
```

The JSON report includes top-label calibration error, conformal set coverage and mean size,
per-class results, and coverage versus error for confidence-based abstention.
It also reports error when only singleton sets are accepted. The PNG shows risk versus coverage.
The split experiment uses stratification to balance class proportions. Conformal coverage is a
marginal guarantee under exchangeability; the shifted evaluation deliberately violates that
condition. Per-class coverage and coverage after shift are measurements rather than guarantees.
