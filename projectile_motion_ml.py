import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

np.random.seed(42)
OUTDIR = Path("projectile_outputs")
OUTDIR.mkdir(exist_ok=True)

N = 3000
v0 = np.random.uniform(5, 80, size=N)
angle_deg = np.random.uniform(5, 80, size=N)
g = np.random.uniform(8.5, 11.0, size=N)
angle_rad = np.deg2rad(angle_deg)

R_true = (v0**2) * np.sin(2*angle_rad) / g
H_true = (v0**2) * (np.sin(angle_rad)**2) / (2*g)
T_true = 2 * v0 * np.sin(angle_rad) / g

noise_R = np.random.normal(0, 0.03*np.std(R_true), size=N)
noise_H = np.random.normal(0, 0.03*np.std(H_true), size=N)
noise_T = np.random.normal(0, 0.03*np.std(T_true), size=N)

R = R_true + noise_R
H = H_true + noise_H
T = T_true + noise_T

df = pd.DataFrame({
    "v0": v0,
    "angle_deg": angle_deg,
    "g": g,
    "range": R,
    "max_height": H,
    "flight_time": T
})
df.to_csv(OUTDIR / "projectile_dataset.csv", index=False)

X = df[["v0", "angle_deg", "g"]].values
y_R = df["range"].values
y_H = df["max_height"].values
y_T = df["flight_time"].values

X_train, X_test, yR_train, yR_test = train_test_split(X, y_R, test_size=0.2, random_state=42)
_, _, yH_train, yH_test = train_test_split(X, y_H, test_size=0.2, random_state=42)
_, _, yT_train, yT_test = train_test_split(X, y_T, test_size=0.2, random_state=42)

def fit_and_report(name, model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    mae = mean_absolute_error(yte, pred)
    r2 = r2_score(yte, pred)
    print(f"{name}: MAE={mae:.4f}, R^2={r2:.4f}")
    return pred

print("\n=== Predicting RANGE ===")
lrR = LinearRegression()
rfR = RandomForestRegressor(n_estimators=300, random_state=42)
pred_lr_R = fit_and_report("LinearRegression (R)", lrR, X_train, yR_train, X_test, yR_test)
pred_rf_R = fit_and_report("RandomForest (R)", rfR, X_train, yR_train, X_test, yR_test)

print("\n=== Predicting MAX HEIGHT ===")
lrH = LinearRegression()
rfH = RandomForestRegressor(n_estimators=300, random_state=42)
pred_lr_H = fit_and_report("LinearRegression (H)", lrH, X_train, yH_train, X_test, yH_test)
pred_rf_H = fit_and_report("RandomForest (H)", rfH, X_train, yH_train, X_test, yH_test)

print("\n=== Predicting FLIGHT TIME ===")
lrT = LinearRegression()
rfT = RandomForestRegressor(n_estimators=300, random_state=42)
pred_lr_T = fit_and_report("LinearRegression (T)", lrT, X_train, yT_train, X_test, yT_test)
pred_rf_T = fit_and_report("RandomForest (T)", rfT, X_train, yT_train, X_test, yT_test)

plt.figure(figsize=(6,5))
plt.scatter(yR_test, pred_lr_R, s=10, alpha=0.6, label="LinearReg")
plt.scatter(yR_test, pred_rf_R, s=10, alpha=0.6, label="RandomForest")
minv, maxv = np.min(yR_test), np.max(yR_test)
plt.plot([minv, maxv], [minv, maxv], linestyle="--", label="Ideal = Physics")
plt.xlabel("True Range (m)")
plt.ylabel("Predicted Range (m)")
plt.legend()
plt.tight_layout()
plt.savefig(OUTDIR / "range_truth_vs_pred.png", dpi=200)

print(f"\nSaved dataset to: {OUTDIR / 'projectile_dataset.csv'}")
print(f"Saved plot to:    {OUTDIR / 'range_truth_vs_pred.png'}")
