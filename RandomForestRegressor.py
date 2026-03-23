import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset_fitbit_real_limpo.csv")

df = df.drop(columns=["Id", "date"])

X = df.drop(columns=["days_to_target"])
y = df["days_to_target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42)

model.fit(X_train, y_train)

pred_test = model.predict(X_test)

mae = mean_absolute_error(y_test, pred_test)
rmse = np.sqrt(mean_squared_error(y_test, pred_test))
r2 = r2_score(y_test, pred_test)

print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)

novo_dado = pd.DataFrame(
    [
        {
            "Calories": 2200,
            "TotalSteps": 9500,
            "VeryActiveMinutes": 25,
            "FairlyActiveMinutes": 40,
            "LightlyActiveMinutes": 260,
            "SedentaryMinutes": 620,
            "WeightKg": 78.5,
            "BMI": 26.2,
            "target_weight": 70.0,
        }
    ]
)

print("\n==============================")
print(" PREVISÃO PARA NOVO DADO")
print("==============================")
print(novo_dado.to_string(index=False))

previsao = model.predict(novo_dado)[0]

print("\n==============================")
print("   RESULTADO DA PREVISÃO")
print("==============================")
print(f"Days_to_target previsto: {previsao:.2f} dias")
print("==============================\n")

# Gerando grafico
plt.figure(figsize=(8, 6))
plt.scatter(y_test, pred_test, color="#005cff", alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.title("Valores Reais vs Valores Previstos (Random Forest)")
plt.xlabel("Valores Reais (days_to_target)")
plt.ylabel("Valores Previstos")
plt.grid(alpha=0.3)
plt.show()
