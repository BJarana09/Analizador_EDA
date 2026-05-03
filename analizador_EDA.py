import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Carga del dataset
# Asegúrate de que el archivo esté en la misma carpeta que este script
df = pd.read_csv('DELITOS_SEXUALES_20260503.csv')

# Estandariza fecha para habilitar análisis temporal
df['FECHA HECHO'] = pd.to_datetime(df['FECHA HECHO'], errors='coerce')

# --- PASO 1: Inspección inicial (Guía_EDA.docx) ---
print("--- Dimensiones ---")
print(df.shape) 

print("\n--- Tipos de Datos y Nulos ---")
print(df.info())

print("\n--- Primeras Filas ---")
print(df.head())

# --- PASO 2: Análisis de valores faltantes (Guía_EDA.docx) ---
print("\n--- Valores Faltantes por Columna ---")
nulos_absolutos = df.isna().sum().sort_values(ascending=False)
nulos_porcentaje = (df.isna().mean() * 100).sort_values(ascending=False)
resumen_nulos = pd.DataFrame({
    'nulos': nulos_absolutos,
    'porcentaje_%': nulos_porcentaje.round(2)
})
print(resumen_nulos[resumen_nulos['nulos'] > 0] if (resumen_nulos['nulos'] > 0).any() else "Sin nulos detectados")

# Clasificación sugerida en base al % de nulos (guía)
print("\n--- Recomendación rápida para nulos ---")
for col, pct in nulos_porcentaje.items():
    if pct == 0:
        continue
    if pct < 5:
        recomendacion = "Imputación simple (media/mediana/moda)"
    elif pct <= 30:
        recomendacion = "Imputación avanzada (KNN/Iterative)"
    else:
        recomendacion = "Evaluar eliminar columna"
    print(f"{col}: {pct:.2f}% -> {recomendacion}")

# --- PASO 4: Duplicados y consistencia (Guía_EDA.docx) ---
print(f"\nDuplicados exactos detectados: {df.duplicated().sum()}")
# df = df.drop_duplicates() # Opcional: eliminar duplicados si existen

# Duplicados por llaves geográficas/temporales si existen
subset_cols = [c for c in ['FECHA HECHO', 'COD_DEPTO', 'COD_MUNI', 'SEXO', 'ZONA'] if c in df.columns]
if subset_cols:
    duplicados_subset = df.duplicated(subset=subset_cols).sum()
    print(f"Duplicados por subconjunto ({subset_cols}): {duplicados_subset}")

# Validación de rangos lógicos en CANTIDAD
if 'CANTIDAD' in df.columns:
    invalidos_cantidad = (df['CANTIDAD'] < 0).sum()
    print(f"Registros con CANTIDAD negativa: {invalidos_cantidad}")

# --- PASO 3: Estadísticas descriptivas (Guía_EDA.docx) ---
print("\n--- Estadísticas Descriptivas ---")
print(df.describe())

if len(df.select_dtypes(include=[np.number]).columns) > 0:
    print("\n--- Skewness y Kurtosis (numéricas) ---")
    print(df.select_dtypes(include=[np.number]).agg(['skew', 'kurt']).T)

# Perfil de variables categóricas (frecuencia y cardinalidad)
columnas_categoricas = df.select_dtypes(include=['object', 'category']).columns
if len(columnas_categoricas) > 0:
    print("\n--- Cardinalidad Variables Categóricas ---")
    for col in columnas_categoricas:
        print(f"{col}: {df[col].nunique(dropna=True)} valores únicos")

# --- PASO 5: Detección de Outliers por IQR (Guía_EDA.docx) ---
def detect_outliers_iqr(data):
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data < lower_bound) | (data > upper_bound)]


def detect_outliers_zscore(data, threshold=3):
    std = data.std()
    if std == 0 or np.isnan(std):
        return pd.Series(dtype=float)
    z_scores = (data - data.mean()) / std
    return data[np.abs(z_scores) > threshold]

# --- PASO 6: Visualización de distribuciones (Guía_EDA.docx) ---
sns.set_theme(style="whitegrid", palette="colorblind")

# Columnas numéricas disponibles
columnas_numericas = df.select_dtypes(include=[np.number]).columns

if len(columnas_numericas) > 0 and 'CANTIDAD' in df.columns:
    outliers_iqr = detect_outliers_iqr(df['CANTIDAD'].dropna())
    outliers_zscore = detect_outliers_zscore(df['CANTIDAD'].dropna())
    print(f"\nOutliers en CANTIDAD (IQR): {len(outliers_iqr)}")
    print(f"Outliers en CANTIDAD (Z-score > 3): {len(outliers_zscore)}")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df['CANTIDAD'], bins=30, kde=True, color='steelblue')
    plt.title('Distribución de CANTIDAD')
    plt.xlabel('CANTIDAD')

    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['CANTIDAD'], color='lightcoral')
    plt.title('Outliers en CANTIDAD')
    plt.xlabel('CANTIDAD')

    plt.tight_layout()
    plt.show()

    # --- PASO 7A: Tendencia temporal mensual ---
    if df['FECHA HECHO'].notna().any():
        delitos_mensuales = (
            df.dropna(subset=['FECHA HECHO'])
              .groupby(pd.Grouper(key='FECHA HECHO', freq='MS'))['CANTIDAD']
              .sum()
              .reset_index()
        )
        if not delitos_mensuales.empty:
            plt.figure(figsize=(12, 5))
            sns.lineplot(data=delitos_mensuales, x='FECHA HECHO', y='CANTIDAD', marker='o')
            plt.title('Tendencia Mensual de Delitos (Suma CANTIDAD)')
            plt.xlabel('Fecha')
            plt.ylabel('CANTIDAD')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()

    # --- Visualizaciones para categóricas (frecuencia) ---
    for col in columnas_categoricas:
        top_cat = (
            df[col].fillna('SIN_DATO')
              .value_counts()
              .head(10)
              .reset_index()
        )
        top_cat.columns = [col, 'frecuencia']
        plt.figure(figsize=(10, 5))
        sns.barplot(data=top_cat, x='frecuencia', y=col, palette='crest')
        plt.title(f'Top categorías en {col}')
        plt.xlabel('Frecuencia')
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()

    # --- PASO 7B: Comparativos por variables categóricas ---
    if 'DEPARTAMENTO' in df.columns:
        top_departamentos = (
            df.groupby('DEPARTAMENTO', dropna=False)['CANTIDAD']
              .sum()
              .sort_values(ascending=False)
              .head(10)
              .reset_index()
        )
        plt.figure(figsize=(12, 6))
        sns.barplot(data=top_departamentos, x='CANTIDAD', y='DEPARTAMENTO', palette='viridis')
        plt.title('Top 10 Departamentos por CANTIDAD')
        plt.xlabel('CANTIDAD')
        plt.ylabel('DEPARTAMENTO')
        plt.tight_layout()
        plt.show()

    if 'MUNICIPIO' in df.columns:
        top_municipios = (
            df.groupby('MUNICIPIO', dropna=False)['CANTIDAD']
              .sum()
              .sort_values(ascending=False)
              .head(10)
              .reset_index()
        )
        plt.figure(figsize=(12, 6))
        sns.barplot(data=top_municipios, x='CANTIDAD', y='MUNICIPIO', palette='magma')
        plt.title('Top 10 Municipios por CANTIDAD')
        plt.xlabel('CANTIDAD')
        plt.ylabel('MUNICIPIO')
        plt.tight_layout()
        plt.show()

    if 'SEXO' in df.columns:
        plt.figure(figsize=(8, 5))
        sexo_counts = (
            df.groupby('SEXO', dropna=False)['CANTIDAD']
              .sum()
              .sort_values(ascending=False)
              .reset_index()
        )
        sns.barplot(data=sexo_counts, x='SEXO', y='CANTIDAD', palette='Set2')
        plt.title('Distribución de CANTIDAD por SEXO')
        plt.xlabel('SEXO')
        plt.ylabel('CANTIDAD')
        plt.tight_layout()
        plt.show()

    if 'ZONA' in df.columns:
        plt.figure(figsize=(8, 5))
        zona_counts = (
            df.groupby('ZONA', dropna=False)['CANTIDAD']
              .sum()
              .sort_values(ascending=False)
              .reset_index()
        )
        sns.barplot(data=zona_counts, x='ZONA', y='CANTIDAD', palette='pastel')
        plt.title('Distribución de CANTIDAD por ZONA')
        plt.xlabel('ZONA')
        plt.ylabel('CANTIDAD')
        plt.tight_layout()
        plt.show()

    # Numérica vs categórica: boxplot agrupado
    if 'SEXO' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x='SEXO', y='CANTIDAD', palette='Set3')
        plt.title('CANTIDAD por SEXO (Boxplot)')
        plt.xlabel('SEXO')
        plt.ylabel('CANTIDAD')
        plt.tight_layout()
        plt.show()

    # Categórica vs categórica: tabla de contingencia + heatmap
    if 'SEXO' in df.columns and 'ZONA' in df.columns:
        cont_sexo_zona = pd.crosstab(df['SEXO'].fillna('SIN_DATO'), df['ZONA'].fillna('SIN_DATO'))
        plt.figure(figsize=(8, 5))
        sns.heatmap(cont_sexo_zona, annot=True, fmt='d', cmap='YlGnBu')
        plt.title('Tabla de Contingencia: SEXO vs ZONA')
        plt.xlabel('ZONA')
        plt.ylabel('SEXO')
        plt.tight_layout()
        plt.show()

    # --- PASO 7: Análisis multivariado / Correlación (Guía_EDA.docx) ---
    correlation_matrix = df.corr(numeric_only=True)
    if not correlation_matrix.empty and correlation_matrix.shape[0] > 1:
        plt.figure(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", square=True)
        plt.title('Mapa de Calor de Correlaciones')
        plt.tight_layout()
        plt.show()
    else:
        print("\n[!] No hay suficientes columnas numéricas para calcular correlaciones útiles.")

    # --- PASO 8: Cierre y plan de acción (resumen breve) ---
    print("\n--- Resumen Ejecutivo EDA ---")
    print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}")
    print(f"Total de celdas nulas: {df.isna().sum().sum()}")
    print(f"Duplicados exactos: {df.duplicated().sum()}")
    print("Plan sugerido: tratar nulos, validar outliers detectados, codificar categóricas y preparar partición train/test.")
else:
    print("\n[!] No se encontraron columnas numéricas para generar gráficas.")