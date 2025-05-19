import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Configurar la semilla aleatoria para reproducibilidad
np.random.seed(42)


def generate_flight_data(start_date='2023-01-01', end_date='2023-12-31'):
    """
    Genera datos simulados de vuelos para modelado de demanda
    """
    # Convertir fechas a datetime
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    # Crear un rango de fechas
    date_range = pd.date_range(start=start, end=end, freq='D')

    # Destinos populares desde Barcelona (base de Volotea)
    origins = ['BCN']
    destinations = ['PMI', 'IBZ', 'MAH', 'ALC', 'SVQ', 'BIO', 'OVD', 'VLC', 'AGP', 'TFS']

    # Inicializar listas para almacenar datos
    dates = []
    origin_list = []
    destination_list = []
    day_of_week = []
    is_holiday = []
    is_weekend = []
    season = []
    base_demand = []
    price = []
    competitor_price = []
    events = []
    actual_demand = []

    # Definir temporadas (1: alta, 0: baja)
    def get_season(date):
        month = date.month
        if month in [6, 7, 8]:  # Verano
            return 1
        elif month in [12, 1]:  # Navidad/Año Nuevo
            return 1
        elif month in [3, 4]:  # Semana Santa
            return 0.7
        else:
            return 0

    # Definir principales festivos en España
    holidays = [
        '2023-01-01', '2023-01-06',  # Año Nuevo, Reyes
        '2023-04-07', '2023-04-10',  # Semana Santa
        '2023-05-01',  # Día del Trabajo
        '2023-08-15',  # Asunción
        '2023-10-12',  # Fiesta Nacional
        '2023-11-01',  # Todos los Santos
        '2023-12-06', '2023-12-08',  # Constitución, Inmaculada
        '2023-12-25'  # Navidad
    ]
    holidays = [pd.to_datetime(h) for h in holidays]

    # Generar datos para cada ruta y día
    for origin in origins:
        for destination in destinations:
            # Base demand diferente para cada ruta
            route_popularity = np.random.uniform(0.5, 1.5) * 100

            for date in date_range:
                dates.append(date)
                origin_list.append(origin)
                destination_list.append(destination)

                dow = date.dayofweek
                day_of_week.append(dow)

                # Es fin de semana
                is_weekend.append(1 if dow >= 5 else 0)

                # Es festivo
                holiday = 1 if date in holidays or (date + timedelta(days=1)) in holidays else 0
                is_holiday.append(holiday)

                # Temporada
                current_season = get_season(date)
                season.append(current_season)

                # Demanda base para esta ruta en este día
                # Factores: popularidad de ruta, día semana, temporada
                demand_base = route_popularity * (1 + 0.3 * (dow == 5 or dow == 6)) * (1 + 0.5 * current_season) * (
                            1 + holiday)

                # Añadir algo de ruido para mayor realismo
                demand_base = demand_base * np.random.normal(1, 0.1)
                base_demand.append(int(demand_base))

                # Precio (más alto en temporada alta o festivos)
                base_price = 50 + 70 * current_season + 30 * holiday + 20 * (dow >= 5)
                route_price = base_price * route_popularity * 0.01 * np.random.normal(1, 0.05)
                price.append(round(route_price, 2))

                # Precio competidor (correlacionado pero con variación)
                comp_price = route_price * np.random.normal(1.1, 0.15)
                competitor_price.append(round(comp_price, 2))

                # Eventos especiales (0: ninguno, 1-5: magnitud del evento)
                special_event = 0
                if np.random.random() < 0.05:  # 5% de probabilidad de evento especial
                    special_event = np.random.randint(1, 6)
                events.append(special_event)

                # Demanda real (base + efectos de precio + eventos aleatorios)
                price_elasticity = -0.7  # Elasticidad del precio
                price_effect = ((route_price - base_price) / base_price) * price_elasticity

                competitor_effect = 0.3 * ((comp_price - route_price) / route_price)
                competitor_effect = max(min(competitor_effect, 0.5), -0.3)  # Limitar efecto

                event_effect = special_event * 0.15

                # Demanda final
                final_demand = demand_base * (1 + price_effect + competitor_effect + event_effect)
                final_demand = max(int(final_demand), 0)  # No permitir valores negativos
                actual_demand.append(final_demand)

    # Crear DataFrame
    df = pd.DataFrame({
        'fecha': dates,
        'origen': origin_list,
        'destino': destination_list,
        'dia_semana': day_of_week,
        'fin_de_semana': is_weekend,
        'festivo': is_holiday,
        'temporada': season,
        'demanda_base': base_demand,
        'precio': price,
        'precio_competencia': competitor_price,
        'evento_especial': events,
        'demanda_real': actual_demand
    })

    return df


# Generar los datos
vuelos_df = generate_flight_data()

# Guardar a CSV para uso posterior
vuelos_df.to_csv('datos_vuelos_simulados.csv', index=False)

# Mostrar las primeras filas
print(vuelos_df.head())

# Análisis exploratorio básico
print("\nEstadísticas descriptivas:")
print(vuelos_df.describe())

# Visualizaciones básicas
plt.figure(figsize=(12, 6))
sns.lineplot(x='fecha', y='demanda_real',
             hue='destino', data=vuelos_df[vuelos_df['destino'].isin(['PMI', 'IBZ', 'MAH'])],
             errorbar=None)
plt.title('Demanda por destino a lo largo del año')
plt.xlabel('Fecha')
plt.ylabel('Demanda (pasajeros)')
plt.tight_layout()
plt.savefig('demanda_por_destino.png')

# Relación precio-demanda
plt.figure(figsize=(10, 6))
sns.scatterplot(x='precio', y='demanda_real',
                hue='temporada', size='fin_de_semana',
                data=vuelos_df.sample(1000), alpha=0.6)
plt.title('Relación Precio-Demanda')
plt.xlabel('Precio (€)')
plt.ylabel('Demanda (pasajeros)')
plt.tight_layout()
plt.savefig('precio_vs_demanda.png')

print("\nAnálisis y gráficos generados correctamente.")