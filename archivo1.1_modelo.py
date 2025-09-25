import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.DataFrame({
    "algebra":     [7, 5, 6, 3, 8, 9, 4, 6, 2, 7],
    "estadistica": [6, 5, 7, 2, 9, 8, 3, 7, 4, 6],
    "experiencia": [1, 2, 3, 1, 4, 5, 2, 3, 1, 4],
    "proyectos":   [0, 2, 1, 0, 3, 4, 1, 2, 0, 3],
    "area_trabajo": ["investigación", "producto", "consultoria", "investigación", "producto",
                     "consultoria", "investigación", "producto", "consultoria", "investigación"],
    "aprueba":     [1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
})
print("Dataset:")
print(data)

X_num = data[["algebra", "estadistica", "experiencia", "proyectos"]]
X_cat = data[["area_trabajo"]]
y = data["aprueba"]
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)
encoder = OneHotEncoder(sparse_output=False)
X_cat_encoded = encoder.fit_transform(X_cat)
X_processed = np.concatenate([X_num_scaled, X_cat_encoded], axis=1)
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.3, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n--- REALES ---")
print(y_test.values)
print("--- PREDICCIONES ---")
print(y_pred)

print("\nMétricas del modelo:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))

muestra = X_test[0].reshape(1, -1)
print("\n--- PREDICCIÓN INDIVIDUAL ---")
print("Etiqueta real:", y_test.iloc[0])
print("Predicción:", model.predict(muestra)[0])

valores = data["algebra"].values
media = sum(valores) / len(valores)
var_manual = sum((x - media) ** 2 for x in valores) / len(valores)
std_manual = var_manual ** 0.5
var_numpy = np.var(valores)
std_numpy = np.std(valores)

print("\n--- VARIANZA Y DESVIACIÓN ESTÁNDAR (columna 'algebra') ---")
print("Varianza manual:", var_manual)
print("Desviación estándar manual:", std_manual)
print("Varianza con NumPy:", var_numpy)
print("Desviación estándar con NumPy:", std_numpy)
