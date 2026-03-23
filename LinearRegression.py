import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_fitbit_real_limpo.csv")

y = df["days_to_target"]

X = df.drop(columns=["date", "Id", "days_to_target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Modelo treinado com sucesso!")
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.5f}")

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

previsao = modelo.predict(novo_dado)[0]

print("\n==============================")
print("   RESULTADO DA PREVISÃO")
print("==============================")
print(f"Days_to_target previsto: {previsao:.2f} dias")
print("==============================\n")

# Gerando grafico
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="#005cff")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.title("Valores Reais vs Valores Previstos")
plt.xlabel("Valores Reais (days_to_target)")
plt.ylabel("Valores Previstos")
plt.grid(True, alpha=0.3)
plt.show()
