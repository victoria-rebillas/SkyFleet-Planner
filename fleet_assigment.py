import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta
import pulp as pl

# Cargar el modelo previamente entrenado
try:
    modelo = joblib.load('modelo_prediccion_demanda.pkl')
    print("Modelo cargado correctamente.")
except FileNotFoundError:
    print("Modelo no encontrado. Ejecuta primero el script de entrenamiento.")
    exit()

# Cargar datos simulados
try:
    df = pd.read_csv('datos_vuelos_simulados.csv')
    df['fecha'] = pd.to_datetime(df['fecha'])
    print("Datos cargados correctamente.")
except FileNotFoundError:
    print("Archivo de datos no encontrado.")
    exit()

# Definir una fecha para la planificación (por ejemplo: próxima semana)
fecha_actual = pd.to_datetime('2023-12-01')  # Simulamos que estamos en esta fecha
horizonte_dias = 7  # Planificamos para la próxima semana

# Definir capacidad y recursos
flota = {
    'A320': {'capacidad': 180, 'cantidad': 5, 'costo_hora': 4500},
    'A319': {'capacidad': 156, 'cantidad': 3, 'costo_hora': 4000},
    'A321': {'capacidad': 220, 'cantidad': 2, 'costo_hora': 5000}
}

# Rutas y tiempos de vuelo (en horas)
tiempos_vuelo = {
    'PMI': 0.75,  # Palma de Mallorca
    'IBZ': 1.0,  # Ibiza
    'MAH': 0.85,  # Menorca
    'ALC': 1.0,  # Alicante
    'SVQ': 1.25,  # Sevilla
    'BIO': 1.25,  # Bilbao
    'OVD': 1.5,  # Asturias
    'VLC': 0.85,  # Valencia
    'AGP': 1.3,  # Málaga
    'TFS': 3.0  # Tenerife
}


def preparar_datos_prediccion(fecha, origen, destino, precio, precio_competencia=None):
    """Prepara datos para hacer una predicción con nuestro modelo"""
    row = pd.DataFrame({
        'mes': [fecha.month],
        'dia': [fecha.day],
        'dia_semana': [fecha.dayofweek],
        'fin_de_semana': [1 if fecha.dayofweek >= 5 else 0],
        'festivo': [0],  # Simplificado, en producción tendríamos un calendario de festivos
        'temporada': [1 if fecha.month in [6, 7, 8, 12, 1] else 0],  # Simplificado
        'precio': [precio],
        'precio_competencia': [precio_competencia if precio_competencia else precio * 1.1],
        'evento_especial': [0]  # Simplificado, en producción tendríamos un calendario de eventos
    })
    return row


def predecir_demanda(fecha, origen, destino, precio, precio_competencia=None):
    """Predice la demanda para una ruta y fecha específica"""
    datos = preparar_datos_prediccion(fecha, origen, destino, precio, precio_competencia)
    demanda = modelo.predict(datos)[0]
    return max(0, round(demanda))


# Función para optimizar la asignación de aviones a rutas
def optimizar_asignacion_flota(predicciones_demanda, origen='BCN'):
    """
    Optimiza la asignación de flota a rutas basándose en predicciones de demanda
    utilizando Programación Lineal Entera
    """
    print("\n=== OPTIMIZACIÓN DE ASIGNACIÓN DE FLOTA ===")
    print(f"Origen: {origen}, Fecha: {predicciones_demanda['fecha'].iloc[0].strftime('%Y-%m-%d')}")

    # Preparar datos
    rutas = predicciones_demanda['destino'].unique()
    tipos_avion = list(flota.keys())

    # Crear el problema de optimización
    prob = pl.LpProblem("Asignacion_Flota", pl.LpMaximize)

    # Variables de decisión: x[avion][ruta] = 1 si el avión se asigna a la ruta, 0 en caso contrario
    x = pl.LpVariable.dicts("Asignacion",
                            [(t, r) for t in tipos_avion for r in rutas],
                            lowBound=0,
                            upBound=1,
                            cat=pl.LpInteger)

    # Función objetivo: maximizar ingresos - costos
    ingresos = []
    costos = []

    for r in rutas:
        for t in tipos_avion:
            demanda_ruta = predicciones_demanda[predicciones_demanda['destino'] == r]['demanda'].values[0]
            precio_ruta = predicciones_demanda[predicciones_demanda['destino'] == r]['precio'].values[0]
            capacidad_avion = flota[t]['capacidad']

            # Los ingresos dependen de la demanda y capacidad del avión
            pasajeros_esperados = min(demanda_ruta, capacidad_avion)
            ingreso = pasajeros_esperados * precio_ruta

            # El costo depende del tiempo de vuelo y costo por hora del avión
            tiempo_vuelo = tiempos_vuelo[r]
            costo = flota[t]['costo_hora'] * tiempo_vuelo

            # Añadir términos a la función objetivo
            ingresos.append(ingreso * x[(t, r)])
            costos.append(costo * x[(t, r)])

    # Función objetivo: maximizar beneficio
    prob += pl.lpSum(ingresos) - pl.lpSum(costos)

    # Restricción: no podemos usar más aviones de los que tenemos
    for t in tipos_avion:
        prob += pl.lpSum(x[(t, r)] for r in rutas) <= flota[t]['cantidad'], f"Limite_Aviones_{t}"

    # Restricción: cada ruta debe tener como máximo un avión asignado
    for r in rutas:
        prob += pl.lpSum(x[(t, r)] for t in tipos_avion) <= 1, f"Maximo_Un_Avion_{r}"

    # Resolver el problema
    prob.solve(pl.PULP_CBC_CMD(msg=False))

    print(f"Estado de la optimización: {pl.LpStatus[prob.status]}")

    # Presentar resultados
    if prob.status == 1:  # Optimal
        print("\nAsignación óptima de flota:")

        resultados = []
        for r in rutas:
            for t in tipos_avion:
                if pl.value(x[(t, r)]) > 0.5:  # Asignado
                    demanda_ruta = predicciones_demanda[predicciones_demanda['destino'] == r]['demanda'].values[0]
                    precio_ruta = predicciones_demanda[predicciones_demanda['destino'] == r]['precio'].values[0]
                    capacidad = flota[t]['capacidad']
                    tiempo = tiempos_vuelo[r]
                    costo = flota[t]['costo_hora'] * tiempo
                    pasajeros = min(demanda_ruta, capacidad)
                    factor_ocupacion = pasajeros / capacidad * 100
                    ingreso = pasajeros * precio_ruta
                    beneficio = ingreso - costo

                    resultados.append({
                        'Destino': r,
                        'Avión': t,
                        'Capacidad': capacidad,
                        'Demanda': round(demanda_ruta),
                        'Pasajeros': round(pasajeros),
                        'Factor Ocupación': round(factor_ocupacion, 1),
                        'Precio': round(precio_ruta, 2),
                        'Ingreso': round(ingreso),
                        'Costo': round(costo),
                        'Beneficio': round(beneficio)
                    })

        # Mostrar tabla de resultados
        resultados_df = pd.DataFrame(resultados)
        print("\nResumen de la asignación:")
        print(resultados_df[['Destino', 'Avión', 'Demanda', 'Capacidad', 'Factor Ocupación', 'Beneficio']])

        # Calcular métricas globales
        total_ingresos = resultados_df['Ingreso'].sum()
        total_costos = resultados_df['Costo'].sum()
        total_beneficio = resultados_df['Beneficio'].sum()
        total_pasajeros = resultados_df['Pasajeros'].sum()
        rutas_servidas = len(resultados_df)
        demanda_no_servida = predicciones_demanda[~predicciones_demanda['destino'].isin(resultados_df['Destino'])][
            'demanda'].sum()

        print(f"\nResumen económico:")
        print(f"Total Ingresos: €{total_ingresos:,.2f}")
        print(f"Total Costos: €{total_costos:,.2f}")
        print(f"Beneficio: €{total_beneficio:,.2f}")
        print(f"Rutas servidas: {rutas_servidas} de {len(rutas)}")
        print(f"Demanda no servida: {demanda_no_servida:.0f} pasajeros")

        # Visualizar asignación de flota
        plt.figure(figsize=(12, 6))

        # Crear un mapa de colores para los tipos de aviones
        colores_aviones = {'A319': 'skyblue', 'A320': 'coral', 'A321': 'lightgreen'}

        # Ordenar por beneficio para mejor visualización
        resultados_df = resultados_df.sort_values('Beneficio', ascending=False)

        # Crear barras de beneficio
        bars = plt.bar(resultados_df['Destino'], resultados_df['Beneficio'],
                       color=[colores_aviones[avion] for avion in resultados_df['Avión']])

        # Añadir etiquetas y título
        plt.title('Beneficio por Ruta y Tipo de Avión Asignado')
        plt.xlabel('Destino')
        plt.ylabel('Beneficio (€)')
        plt.xticks(rotation=45)

        # Añadir leyenda para tipos de aviones
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=colores_aviones[t], label=t) for t in colores_aviones]
        plt.legend(handles=legend_elements)

        # Añadir etiquetas de factor de ocupación
        for i, bar in enumerate(bars):
            ocupacion = resultados_df.iloc[i]['Factor Ocupación']
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                     f"{ocupacion}%", ha='center', va='bottom', rotation=0,
                     fontsize=9)

        plt.tight_layout()
        plt.savefig('asignacion_flota.png')
        plt.close()

        return resultados_df
    else:
        print("No se encontró una solución óptima.")
        return None


# Principal: Simular planificación para próximos días
print("\n=== SIMULACIÓN DE PLANIFICACIÓN DE OPERACIONES ===")
print(f"Fecha actual: {fecha_actual.strftime('%Y-%m-%d')}")
print(f"Horizonte de planificación: {horizonte_dias} días")

# Generar predicciones de demanda para cada ruta en el horizonte de planificación
origen = 'BCN'
destinos = list(tiempos_vuelo.keys())
dias_horizonte = [fecha_actual + timedelta(days=i) for i in range(horizonte_dias)]

# Para simplificar, analizaremos un día específico (el primero del horizonte)
dia_analisis = dias_horizonte[0]
print(f"\nAnalizando el día: {dia_analisis.strftime('%Y-%m-%d')}")

# Obtener precios históricos promedio para cada ruta
precios_promedio = df.groupby('destino')['precio'].mean().to_dict()
precios_competencia = df.groupby('destino')['precio_competencia'].mean().to_dict()

# Generar predicciones para todas las rutas en ese día
predicciones = []
for destino in destinos:
    precio = precios_promedio.get(destino, 100)  # Valor por defecto si no hay histórico
    precio_comp = precios_competencia.get(destino, precio * 1.1)

    demanda = predecir_demanda(dia_analisis, origen, destino, precio, precio_comp)

    predicciones.append({
        'fecha': dia_analisis,
        'origen': origen,
        'destino': destino,
        'precio': precio,
        'precio_competencia': precio_comp,
        'demanda': demanda
    })

# Convertir a DataFrame
predicciones_df = pd.DataFrame(predicciones)
print("\nPredicciones de demanda para todas las rutas:")
print(predicciones_df[['destino', 'precio', 'demanda']])

# Visualizar predicciones de demanda
plt.figure(figsize=(12, 6))
bars = plt.bar(predicciones_df['destino'], predicciones_df['demanda'])
plt.title(f'Predicción de Demanda por Ruta para {dia_analisis.strftime("%Y-%m-%d")}')
plt.xlabel('Destino')
plt.ylabel('Demanda (pasajeros)')
plt.xticks(rotation=45)

# Añadir etiquetas de precio
for i, bar in enumerate(bars):
    precio = predicciones_df.iloc[i]['precio']
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'€{precio:.0f}', ha='center', va='center',
             fontsize=9, color='black')

plt.tight_layout()
plt.savefig('prediccion_demanda_rutas.png')
plt.close()


# Ejecutar optimización de flota
resultados_optimizacion = optimizar_asignacion_flota(predicciones_df, origen)

# Análisis de sensibilidad de precios
print("\n=== ANÁLISIS DE SENSIBILIDAD DE PRECIOS ===")

# Seleccionar una ruta para análisis (la de mayor demanda)
ruta_analisis = predicciones_df.iloc[predicciones_df['demanda'].argmax()]['destino']
precio_base = predicciones_df[predicciones_df['destino'] == ruta_analisis]['precio'].values[0]

print(f"Analizando sensibilidad de precios para la ruta {origen}-{ruta_analisis}")
print(f"Precio base: €{precio_base:.2f}")

# Generar rango de precios para análisis
factores_precio = np.linspace(0.7, 1.3, 10)  # -30% a +30%
precios_analisis = [precio_base * factor for factor in factores_precio]

# Calcular demanda e ingresos para cada precio
resultados_sensibilidad = []
for precio in precios_analisis:
    demanda = predecir_demanda(dia_analisis, origen, ruta_analisis, precio)
    ingreso = precio * demanda

    resultados_sensibilidad.append({
        'Precio': precio,
        'Demanda': demanda,
        'Ingreso': ingreso
    })

# Convertir a DataFrame
sensibilidad_df = pd.DataFrame(resultados_sensibilidad)

# Encontrar el precio óptimo (que maximiza ingresos)
idx_optimo = sensibilidad_df['Ingreso'].argmax()
precio_optimo = sensibilidad_df.iloc[idx_optimo]['Precio']
ingreso_optimo = sensibilidad_df.iloc[idx_optimo]['Ingreso']

print(f"Precio que maximiza ingresos: €{precio_optimo:.2f}")
print(f"Ingreso máximo esperado: €{ingreso_optimo:.2f}")

# Visualizar curva de sensibilidad de precios
fig, ax1 = plt.subplots(figsize=(10, 6))

# Eje para demanda
color = 'tab:blue'
ax1.set_xlabel('Precio (€)')
ax1.set_ylabel('Demanda (pasajeros)', color=color)
ax1.plot(sensibilidad_df['Precio'], sensibilidad_df['Demanda'], 'o-', color=color)
ax1.tick_params(axis='y', labelcolor=color)

# Eje para ingresos
ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Ingreso (€)', color=color)
ax2.plot(sensibilidad_df['Precio'], sensibilidad_df['Ingreso'], 'o-', color=color)
ax2.tick_params(axis='y', labelcolor=color)

# Marcar precio óptimo
plt.axvline(x=precio_optimo, color='k', linestyle='--', alpha=0.5)
plt.title(f'Análisis de Sensibilidad de Precios para Ruta {origen}-{ruta_analisis}')
plt.tight_layout()
plt.savefig('sensibilidad_precios.png')
plt.close()

print("\nSimulación completa. Se han generado visualizaciones para ayudar en la presentación.")
print("Archivos generados:")
print("- prediccion_demanda_rutas.png: Predicción de demanda para todas las rutas")
print("- asignacion_flota.png: Asignación óptima de flota y beneficio por ruta")
print("- sensibilidad_precios.png: Análisis de sensibilidad de precios para maximizar ingresos")