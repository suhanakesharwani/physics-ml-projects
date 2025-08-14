import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from pathlib import Path

np.random.seed(7)
OUTDIR = Path("hvac_outputs")
OUTDIR.mkdir(exist_ok=True)

N_days = 60
samples_per_day = 24
N = N_days * samples_per_day

hour = np.tile(np.arange(24), N_days)
day = np.repeat(np.arange(N_days), samples_per_day)

base_temp = 20 + 8*np.sin(2*np.pi*(hour/24.0 - 0.25))
weather_shift = np.sin(2*np.pi*day/7.0) * 3
Tout = base_temp + weather_shift + np.random.normal(0, 1.2, size=N)

Hum = 55 - 0.25*(Tout - 20) + np.random.normal(0, 3, size=N)
Hum = np.clip(Hum, 20, 90)

Tin_set = 22.0
deltaT = Tin_set - Tout

def sigmoid(x): return 1 / (1 + np.exp(-x))
duty = sigmoid(np.abs(deltaT)/4.0)

k = 0.9
energy_baseline = k * np.abs(deltaT) * duty

energy = energy_baseline + 0.02*Hum + 0.4*sigmoid((hour-8)/2.5) + np.random.normal(0, 0.15, size=N)
energy = np.clip(energy, 0, None)

df = pd.DataFrame({
    "hour": hour,
    "day": day,
    "Tout_C": Tout,
    "Humidity": Hum,
    "Energy_kWh": energy
})
df.to_csv(OUTDIR / "hvac_energy_dataset.csv", index=False)

X = df[["hour", "Tout_C", "Humidity"]].values
y = df["Energy_kWh"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

lr = LinearRegression()
gbr = GradientBoostingRegressor(random_state=7, n_estimators=300, learning_rate=0.05, max_depth=3)

lr.fit(X_train, y_train)
gbr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)
pred_gbr = gbr.predict(X_test)

print("LinearRegression: MAE={:.4f}, R^2={:.4f}".format(mean_absolute_error(y_test, pred_lr), r2_score(y_test, pred_lr)))
print("GradientBoosting: MAE={:.4f}, R^2={:.4f}".format(mean_absolute_error(y_test, pred_gbr), r2_score(y_test, pred_gbr)))

coef = lr.coef_
print("Linear Coefficients [hour, Tout_C, Humidity]:", coef)

plt.figure(figsize=(6,5))
plt.scatter(y_test, pred_gbr, s=10, alpha=0.6, label="GBR")
minv, maxv = np.min(y_test), np.max(y_test)
plt.plot([minv, maxv], [minv, maxv], linestyle="--", label="Ideal")
plt.xlabel("True Energy (kWh)")
plt.ylabel("Predicted Energy (kWh)")
plt.legend()
plt.tight_layout()
plt.savefig(OUTDIR / "energy_truth_vs_pred.png", dpi=200)

plt.figure(figsize=(6,4))
plt.scatter(df["Tout_C"], df["Energy_kWh"], s=6, alpha=0.5)
plt.xlabel("Outdoor Temperature (°C)")
plt.ylabel("HVAC Energy (kWh)")
plt.tight_layout()
plt.savefig(OUTDIR / "energy_vs_temp.png", dpi=200)

print(f"\nSaved dataset to: {OUTDIR / 'hvac_energy_dataset.csv'}")
print(f"Saved plots to:   {OUTDIR / 'energy_truth_vs_pred.png'} and {OUTDIR / 'energy_vs_temp.png'}")
