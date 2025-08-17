# ---------------------------
# PREDICCIÓN DE DIABETES CON SKLEARN
# ---------------------------
# Proyecto: ML Aprensizaje Supervisado
# Autor: Henry Morales carne 2200304
# Asistencia: Elaborado con apoyo de herramientas de IA (ChatGPT, GPT-5 Thinking)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


# ----------------------------
# 1. CARGA Y PREPARACIÓN DE DATOS
# ----------------------------
archivo = "diabetes_binary_health_indicators_BRFSS2015_full.xlsx"
df = pd.read_excel(archivo, engine="openpyxl")
df = df.head(230000)  # limitar por simplicidad y rendimiento



X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# 2. ENTRENAMIENTO DEL MODELO
# ----------------------------
#modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
modelo.fit(X_train, y_train)

# ----------------------------
# 3. EVALUACIÓN DEL MODELO
# ----------------------------
print("\n REPORTE DE CLASIFICACIÓN:\n")
print(classification_report(y_test, modelo.predict(X_test)))

print("""
- Precision: De los casos que el modelo predijo como positivos (ej. diabetes), 
- Recall: De los casos reales con diabetes, ¿cuántos fueron identificados por el modelo?
- F1-score: Equilibrio entre precisión y recall.
- Support: Cantidad de ejemplos reales en cada clase.
""")

# ----------------------------
# 4. INGRESO DE DATOS Y EXPLICACIÓN POR CAMPO
# ----------------------------
campos = {
    'HighBP': "¿Presión arterial alta? (0 = no, 1 = sí): ",
    'HighChol': "¿Colesterol alto? (0 = no, 1 = sí): ",
    'CholCheck': "¿Control de colesterol en 5 años? (0 = no, 1 = sí): ",
    'BMI': "Índice de masa corporal (ej. 25.3): ",
    'Smoker': "¿Ha fumado 100 cigarrillos o más en su vida? (0 = no, 1 = sí): ",
    'Stroke': "¿Ha tenido un derrame cerebral? (0 = no, 1 = sí): ",
    'HeartDiseaseorAttack': "¿Tiene o tuvo enfermedad cardíaca o infarto? (0 = no, 1 = sí): ",
    'PhysActivity': "¿Días con actividad física (0 a 30)?: ",
    'Fruits': "¿Consume frutas a diario? (0 = no, 1 = sí): ",
    'Veggies': "¿Consume verduras a diario? (0 = no, 1 = sí): ",
    'HvyAlcoholConsump': "¿Consumo alto de alcohol? (0 = no, 1 = sí): ",
    'AnyHealthcare': "¿Tiene acceso a atención médica? (0 = no, 1 = sí): ",
    'NoDocbcCost': "¿Ha dejado de ir al médico por costo? (0 = no, 1 = sí): ",
    'GenHlth': "¿Cómo califica su salud? (1 = excelente ... 5 = mala): ",
    'MentHlth': "¿Días de mala salud mental (0 a 30)?: ",
    'PhysHlth': "¿Días de mala salud física (0 a 30)?: ",
    'DiffWalk': "¿Dificultad para caminar o subir escaleras? (0 = no, 1 = sí): ",
    'Sex': "Sexo (0 = mujer, 1 = hombre): ",
    'Age': "Edad en rango (1 = 18-24 ... 13 = 80+): ",
    'Education': "Nivel educativo (1 = sin escuela ... 6 = universidad): ",
    'Income': "Nivel de ingreso (1 = <10k ... 8 = >75k): "
}

valores_usuario = {}
for campo, pregunta in campos.items():
    while True:
        try:
            valor = float(input(pregunta))
            valores_usuario[campo] = valor
            break
        except ValueError:
            print(" Ingresa un número válido.")

nuevo_df = pd.DataFrame([valores_usuario])

# ----------------------------
# 5. PREDICCIÓN
# ----------------------------
resultado = modelo.predict(nuevo_df)[0]
etiquetas = {0: "Sin diabetes", 1: "Prediabetes", 2: "Diabetes"}
print(f"\n  Resultado de la predicción: {etiquetas[resultado]}")

# ----------------------------
# 6. JUSTIFICACIÓN BASADA EN VARIABLES CLAVE
# ----------------------------

# Obtener importancias de las variables
importancias = modelo.feature_importances_
top_features = sorted(zip(importancias, X.columns), reverse=True)[:5]

# Explicación básica basada en valores ingresados
print("\n Principales factores considerados en la predicción:")
for importancia, nombre in top_features:
    valor = valores_usuario[nombre]
    print(f"- {nombre}: {valor} (importancia relativa: {round(importancia, 3)})")

# Mensaje final
print(f"""
El modelo comparó tus respuestas con miles de casos reales previos.

La decisión de clasificar como '{etiquetas[resultado]}' se basó especialmente en:
   - {' , '.join([f'{nombre}' for _, nombre in top_features])}
   - con valores ingresados similares a pacientes con el mismo diagnóstico.
""")
