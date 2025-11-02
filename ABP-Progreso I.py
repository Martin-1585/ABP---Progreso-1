#---1. Importar módulos ------
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

def cargar_datos(nombre_archivo):
    """Carga de los datos del archivo CSV"""
    try:
        df = pd.read_csv(nombre_archivo)
    except FileNotFoundError:
        print(f"Error: El archivo {nombre_archivo} no se encontró")
        return None, None
    
    # Extraer los valores de la columna tiempo (meses)
    t_data = df['t'].values
    
    # Extraer los valores de la zonas 1,2 y 3
    zonas_data = {
        'Zona_1': df['Zona_1'].values,
        'Zona_2': df['Zona_2'].values,
        'Zona_3': df['Zona_3'].values
    } 
    # Mostrar un mensqje que idenque que se extrajeron los datos correctamente
    print("Datos cargados correctamente")
    return t_data, zonas_data

# Variables de tiempo y concentración por zona, asignación a la función cargar_datos
t_data, zonas_data = cargar_datos('contaminantes.csv')

# Si la carga de datos falla, se debe salir del programa
if t_data is None:
    exit() 

# Crea una lista con los nombre de la zonas, para luego ser impresas en consola
nombres_zonas = list(zonas_data.keys())
print("Zonas disponibles:", nombres_zonas)

# 2.-------Ecuaciones diferenciales -----------
# Ecuación diferencial (Modelo 1)
def edo_modelo1(t, C, k):
    return k * (t+2) * (np.log(t+1)/(t**2 + 3))

# Ecuación diferencial (Modelo 2)
def edo_modelo2(t, C, k):
    # EDO con problema de estabilidad (overflow) para C negativos, es decir, si C toma valores positivos o negativos muy grandes el resultado a obtener execederá los límites de la computadora
    return k * (C-5) * (C-10) * np.exp(-C)

# Ecuación diferencial (Modelo 3)
def edo_modelo3(t, C, k):
    return k * (t**2 * np.exp(-np.sqrt(t)) + C/2)

# --- CORRECCIÓN DE ESTABILIDAD: FUNCIÓN PARA LA EDO 2 ---
def event_stop_negative_C(t, C):
    """
    Detiene la integración si C cae por debajo de -100, evitando el overflow en np.exp(-C).
    """
    return C[0] + 100 
# El evento se activa cuando C[0] + 100 = 0, es decir, cuando C[0] = -100
event_stop_negative_C.terminal = True 
# La dirección -1 se activa solo cuando C tiende a decrecer o acercarse a los valores negativos
event_stop_negative_C.direction = -1 

# 3.------Simulación de los modelos y cálculo de constantes -------
def simular_modelo(t, C0, k, edo_func):
    """
        Simula el modelo
        Variables:
        t: Variable independiente (meses)
        C(t): Concentración de contaminante con respecto al tiempo t
        k: Constante de proporcionalidad
        """
    # Definir el intervalo de tiempo para la integración
    t_span = (t[0], t[-1])
    
    # Solo aplicamos el evento de restricción a la EDO 2
    events_list = [event_stop_negative_C] if edo_func is edo_modelo2 else None
    # Haciendo uso de la función solv_ivpo se resuelva cada modelo de EDO
    solve = solve_ivp(
        # La función lambda toma parámetros y regresa una única expresión, en este caso se pasa los parámetros t, C
        # Seguido del parámetro que llama al tipo de modelo de EDO que se va a usar, 
        # asegurando que cada modelo sea usado para determinar cual representa mejor el comportameiento de la zona
        fun=lambda t, C : edo_func(t, C, k),
        t_span = t_span, # Intervalo de tiempo
        y0 = [C0], # Condición inicial
        t_eval = t, # Puntos donde se evalúa la solución
        events = events_list # Eventos a detener, solo aplica para la EDO 2
    )
    
    # status 1 indica que se detuvo por un evento terminal (evento de overflow evitado)
    if solve.success or solve.status == 1: 
        return solve.y[0]
    else:
        # En caso de otro fallo, se devuelve un array de NaNs
        return np.full_like(t, np.nan)

def calcular_constantes(t_data, C_data, modelo_func, p0_estimated):
    try:
        # Haciendo uso de la función curve_fit se ajustan los parámetros C0 y k
        parametros_optimos, covarianza = curve_fit(
            f=lambda t, C0, k: simular_modelo(t, C0, k, modelo_func), # Con la función lambda se llama a los parámetros tiempo, Concentración inicial y constante de proporcionalidad
            xdata=t_data, # Valores para la recta horizontal (tiempo)
            ydata=C_data, # Valores para la recta vertical (concentración)
            p0=p0_estimated, # Valores iniciales estimados para C0 y k
            maxfev=5000 # Aumenta el número máximo de evaluaciones de función para mejorar la convergencia
        )
        # Obtener los parámetros ajustados
        C0_opt, k_opt = parametros_optimos
        # Simular las EDO con los parámetros óptimos
        C_model = simular_modelo(t_data, C0_opt, k_opt, modelo_func)
        # Verificar si la simulación fue exitosa
        if np.any(np.isnan(C_model)):
             raise RuntimeError("Simulación fallida después de curve_fit")
        # Se calcula la variación error entre los datos y el modelo simulado     
        error = C_data - C_model
        # Se hace uso del RMSE para evaluar la calidad del ajuste
        # La RSME es la raíz del error cuadrático medio
        # Este método nos permite determinar cual es el modelo que más se acerca a presentar el comportamiento de los datos
        rmse = np.sqrt(np.mean(error**2))
        return C0_opt, k_opt, rmse
    except RuntimeError as e:
        # Se imprime el error solo si es relevante
        if "Simulación fallida" in str(e) or "Optimum parameters not found" in str(e):
            print(f"Error al ajustar parámetros: {e}")
        return None, None, np.inf
# 4.------Identifación de la mejor EDO para cada zona -------
# Se crea una lista para almacenar los resultados de cada ajuste
# La lista esta vacía
results_adjust = []
# se crea una lista para los modelos con C0_estimado, t=0
modelos = [ 
    (1, edo_modelo1, [0.4, 0.05]), 
    (2, edo_modelo2, [8.0, 0.005]),
    (3, edo_modelo3, [0.06, 0.1])
]
# Mediante una matriz se evalua cada EDO para cada zona
for num_modelo, modelo_func, p0_estimated in modelos:
    for zona in nombres_zonas:
        C_data = zonas_data[zona]
        # Se llama a la función calcular_constantes para obtener C0, k y RMSE
        C0, k, rmse = calcular_constantes(t_data, C_data, modelo_func, p0_estimated)
        if rmse != np.inf:
            results_adjust.append({ # Se almacenan los resultados en la lista results_adjust
                'EDO': f'EDO {num_modelo}',
                'Zona': zona,
                'C0': C0,
                'k': k,
                'RMSE': rmse
            })
# Se hace uso de un data frame para almacenar diferentes tipos de datos en columnas      
df_resultados = pd.DataFrame(results_adjust)
# --- 5. DETERMINACIÓN DE LA MEJOR EDO POR ZONA ---
print("\n" + "*"*50)
print("RESULTADOS DEL AJUSTE Y CÁLCULO DE CONSTANTES")
print("*"*50)
if not df_resultados.empty:
    print(df_resultados.to_string())
else:
    print("No se pudieron obtener resultados de ajuste válidos.")

print("\n" + "="*50)
print("ASIGNACIÓN DE EDO A ZONA (PARTE A - MEJOR EDO POR ZONA)")
print("="*50)

# Encontrar la mejor EDO (mínimo RMSE) para CADA ZONA
if not df_resultados.empty:
    mejor_ajuste = df_resultados.loc[df_resultados.groupby('Zona')['RMSE'].idxmin()]

    for index, row in mejor_ajuste.iterrows():
        print(f"La **{row['Zona']}** se corresponde con la **{row['EDO']}** (RMSE: {row['RMSE']:.4f})")
        print(f"-> Constantes de Proporcionalidad Óptimas:")
        print(f"k = {row['k']:.4f}") 
        print(f"C0 = {row['C0']:.4f}\n")
else:
    print("No hay datos para realizar la asignación.")

# --- 6. GRAFICACIÓN DE LA MEJOR ASIGNACIÓN ---
print("\n" + "="*50)
print("GRAFICANDO LA MEJOR ASIGNACIÓN ZONA -> EDO (Mínimo RMSE por Zona)")
print("="*50)
if not df_resultados.empty:
    # Usamos el mismo DataFrame 'mejor_ajuste' para hacer que los gráficos concuerden con la solución de EDO que se ajuste mejor a la zona
    mejor_asignacion = df_resultados.loc[df_resultados.groupby('Zona')['RMSE'].idxmin()]
    # Se llama a lo modelos de EDO para facilitar su simulación
    funciones_edo = {
        'EDO 1': edo_modelo1,
        'EDO 2': edo_modelo2,
        'EDO 3': edo_modelo3
    }
    # Función para graficar los resultados
    plt.figure(figsize=(15, 5)) 
    # Sobre el índice y la fila iteramos los resultados de la mejor asiganción, y usamos row['Zona']
    for i, (index, row) in enumerate(mejor_asignacion.iterrows()):
        # Extraer datos de la fila
        zona = row['Zona'] 
        # Extrar el numero del modelo de EDO    
        edo_nombre = row['EDO']
        # Extraer la Concentración inicial óptima
        C0_opt = row['C0']
        # Extraer la constante de proporcionalidad óptima
        k_opt = row['k']
        # Extraer el RMSE mínimo para cada zona
        rmse = row['RMSE']
        # Seleccionar la función de EDO correspondiente
        modelo_func = funciones_edo[edo_nombre]
        C_data = zonas_data[zona] 
        
        # Simular el mejor modelo encontrado
        C_model = simular_modelo(t_data, C0_opt, k_opt, modelo_func)
        # Configurar el subplot
        plt.subplot(1, 3, i + 1)
        
        # Datos experimentales
        plt.plot(t_data, C_data, 'o', label=f'Datos Reales ({zona})', color='black', alpha=0.6)
        
        # Modelo simulado
        plt.plot(t_data, C_model, '-', 
                 label=f'{edo_nombre} Simulado', color='tab:blue', linewidth=2)
        
        plt.title(f'{zona} Asignada a {edo_nombre}', fontsize=12)
        plt.xlabel('Tiempo (meses)')
        plt.ylabel('Concentración')
        
        # Mostrar constantes y RMSE en el gráfico
        plt.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nC0: {C0_opt:.4f}\nk: {k_opt:.4f}', 
                 transform=plt.gca().transAxes, fontsize=10, 
                 verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.7))
        
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()