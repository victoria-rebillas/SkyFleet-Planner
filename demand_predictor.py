import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from sklearn.feature_selection import SelectFromModel
import joblib
import warnings

warnings.filterwarnings('ignore')

# Cargar los datos simulados
try:
    df = pd.read_csv('datos_vuelos_simulados.csv')
    print("Datos cargados correctamente.")
except FileNotFoundError:
    print("Archivo de datos no encontrado. Por favor ejecuta primero el script de generación de datos.")
    # Si no tenemos el archivo, podemos generarlo
    from data_generator import generate_flight_data

    df = generate_flight_data()
    df.to_csv('datos_vuelos_simulados.csv', index=False)
    print("Datos generados y guardados correctamente.")

# Convertir fecha a datetime
df['fecha'] = pd.to_datetime(df['fecha'])

# Crear características adicionales para capturar estacionalidad
df['mes'] = df['fecha'].dt.month
df['dia'] = df['fecha'].dt.day
df['trimestre'] = df['fecha'].dt.quarter


# Función para evaluar y mostrar resultados de un modelo
def evaluate_model(y_true, y_pred, model_name="Modelo"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\nEvaluación del {model_name}:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")

    return {'mae': mae, 'rmse': rmse, 'r2': r2}


# Función para visualizar importancia de características
def plot_feature_importance(model, feature_names, top_n=10):
    # Para XGBoost
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    # Para modelos lineales
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_)
    else:
        return

    # Asegurarse de que top_n no exceda el número de características
    top_n = min(top_n, len(feature_names))

    indices = np.argsort(importances)[::-1]
    top_indices = indices[:top_n]

    plt.figure(figsize=(10, 6))
    plt.title('Importancia de Características')
    plt.bar(range(top_n), importances[top_indices])
    plt.xticks(range(top_n), [feature_names[i] for i in top_indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('importancia_caracteristicas.png')
    plt.close()


# Preparar datos para modelado

# Seleccionar una ruta específica para el ejemplo (Barcelona - Palma de Mallorca)
ruta_ejemplo = df[(df['origen'] == 'BCN') & (df['destino'] == 'PMI')].copy()
print(f"\nAnalizando ruta BCN-PMI: {len(ruta_ejemplo)} observaciones")

# Preparar features y target
features = ['mes', 'dia', 'dia_semana', 'fin_de_semana', 'festivo',
            'temporada', 'precio', 'precio_competencia', 'evento_especial']
target = 'demanda_real'

X = ruta_ejemplo[features]
y = ruta_ejemplo[target]

# División temporal de datos (más realista para series temporales)
# Usamos los primeros 9 meses para entrenamiento, el resto para test
split_date = pd.to_datetime('2023-10-01')
X_train = X[ruta_ejemplo['fecha'] < split_date]
X_test = X[ruta_ejemplo['fecha'] >= split_date]
y_train = y[ruta_ejemplo['fecha'] < split_date]
y_test = y[ruta_ejemplo['fecha'] >= split_date]

print(f"Datos de entrenamiento: {X_train.shape[0]} muestras")
print(f"Datos de test: {X_test.shape[0]} muestras")

# Preprocesamiento
categorical_features = []
numeric_features = ['mes', 'dia', 'dia_semana', 'fin_de_semana', 'festivo',
                    'temporada', 'precio', 'precio_competencia', 'evento_especial']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        # Si tuviéramos categorías:
        # ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Entrenamiento y evaluación de diferentes modelos

# 1. Linear Regression
lin_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

lin_pipeline.fit(X_train, y_train)
y_pred_lin = lin_pipeline.predict(X_test)
results_lin = evaluate_model(y_test, y_pred_lin, "Regresión Lineal")

# 2. Random Forest
rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)
results_rf = evaluate_model(y_test, y_pred_rf, "Random Forest")

# 3. XGBoost
xgb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))
])

xgb_pipeline.fit(X_train, y_train)
y_pred_xgb = xgb_pipeline.predict(X_test)
results_xgb = evaluate_model(y_test, y_pred_xgb, "XGBoost")

# Visualizar resultados
plt.figure(figsize=(12, 6))
plt.plot(ruta_ejemplo[ruta_ejemplo['fecha'] >= split_date]['fecha'], y_test, label='Demanda Real')
plt.plot(ruta_ejemplo[ruta_ejemplo['fecha'] >= split_date]['fecha'], y_pred_xgb, label='Predicción XGBoost')
plt.title('Predicción de Demanda vs Demanda Real (BCN-PMI)')
plt.xlabel('Fecha')
plt.ylabel('Demanda (pasajeros)')
plt.legend()
plt.tight_layout()
plt.savefig('prediccion_vs_real.png')

# Mostrar importancia de características para el mejor modelo (XGBoost)
feature_names = numeric_features
xgb_model = xgb_pipeline.named_steps['regressor']
print("\nCaracterísticas más importantes para predicción de demanda:")
plot_feature_importance(xgb_model, feature_names)

# Guardar el mejor modelo
joblib.dump(xgb_pipeline, 'modelo_prediccion_demanda.pkl')
print("\nModelo guardado como 'modelo_prediccion_demanda.pkl'")

# Análisis de la elasticidad del precio
print("\nAnálisis de elasticidad del precio:")

# Crear rangos de precios para ver el impacto en la demanda
ruta_ejemplo_copy = ruta_ejemplo.copy()
precio_medio = ruta_ejemplo_copy['precio'].mean()
rangos_precio = np.linspace(precio_medio * 0.5, precio_medio * 1.5, 10)

# Preparar datos para predicción
X_elasticidad = ruta_ejemplo_copy.iloc[0:1][features].copy()
predicciones = []

for precio in rangos_precio:
    X_temp = X_elasticidad.copy()
    X_temp['precio'] = precio
    pred = xgb_pipeline.predict(X_temp)[0]
    predicciones.append(pred)

# Visualizar la curva de elasticidad de precios
plt.figure(figsize=(10, 6))
plt.plot(rangos_precio, predicciones, marker='o')
plt.title('Elasticidad de Precio: Impacto en la Demanda')
plt.xlabel('Precio (€)')
plt.ylabel('Demanda Predicha (pasajeros)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('elasticidad_precio.png')

# Simular escenarios de optimización de precios
print("\nEscenario de optimización de precios:")
ingresos = rangos_precio * np.array(predicciones)
idx_max = np.argmax(ingresos)
precio_optimo = rangos_precio[idx_max]
demanda_optima = predicciones[idx_max]
ingreso_optimo = ingresos[idx_max]

print(f"Precio óptimo para maximizar ingresos: {precio_optimo:.2f}€")
print(f"Demanda esperada con precio óptimo: {demanda_optima:.0f} pasajeros")
print(f"Ingreso máximo esperado: {ingreso_optimo:.2f}€")

# Visualizar la curva de ingresos
plt.figure(figsize=(10, 6))
plt.plot(rangos_precio, ingresos, marker='o')
plt.axvline(x=precio_optimo, color='r', linestyle='--', label=f'Precio óptimo: {precio_optimo:.2f}€')
plt.title('Optimización de Precios para Maximizar Ingresos')
plt.xlabel('Precio (€)')
plt.ylabel('Ingreso Esperado (€)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('optimizacion_precios.png')

print("\nAnálisis completado. Se han generado gráficos para ayudar en la presentación.")