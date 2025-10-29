# 🎮 Sistema de Recomendación de Videojuegos (Arquitectura Lambda)

Este proyecto implementa un sistema de recomendación de videojuegos que simula la **Arquitectura Lambda**, un patrón de diseño que combina el procesamiento de datos por lotes (Batch) con el procesamiento de datos en tiempo real (Velocidad) para ofrecer resultados rápidos y precisos.

## 💡 Concepto de la Arquitectura Lambda

El sistema se divide en tres capas principales:

1.  **Capa Batch (Histórico):**
    *   **Función:** Procesa un gran volumen de datos históricos (calificaciones de usuarios) para entrenar un modelo de recomendación robusto.
    *   **Implementación:** Utiliza **Filtrado Colaborativo basado en Ítems** (Similitud de Coseno) sobre una matriz de utilidad (Usuario-Juego). El modelo entrenado (`batch_model.joblib`) se guarda para su uso en la Capa de Servicio.

2.  **Capa de Velocidad (Tiempo Real):**
    *   **Función:** Captura y procesa datos nuevos y en tiempo real que llegan al sistema (simulando nuevas calificaciones de un usuario).
    *   **Implementación:** Se simula mediante el **estado de sesión de Streamlit**. Las nuevas calificaciones se almacenan temporalmente y se incorporan inmediatamente al cálculo de recomendaciones.

3.  **Capa de Servicio (Híbrido):**
    *   **Función:** Combina los resultados precalculados de la Capa Batch con los datos actualizados de la Capa de Velocidad para generar recomendaciones dinámicas y actualizadas.
    *   **Implementación:** Una función que toma las calificaciones del usuario (históricas + nuevas) y las pondera con la matriz de similitud de la Capa Batch para predecir los juegos no calificados.

## 🚀 Cómo Ejecutar Localmente

### 1. Requisitos

Asegúrate de tener Python 3.x instalado.

### 2. Instalación de Dependencias

Instala las librerías necesarias utilizando `pip`:

```bash
pip install -r requirements.txt
```

### 3. Ejecución de la Aplicación

Ejecuta la aplicación Streamlit desde el directorio raíz del proyecto:

```bash
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador (normalmente en `http://localhost:8501`).

## ⚙️ Estructura del Proyecto

```
.
├── app.py                  # Script principal de Streamlit con la lógica Lambda
├── data/
│   ├── batch_ratings.csv   # Dataset simulado de calificaciones históricas
│   └── game_names.csv      # Mapeo de IDs de juegos a nombres
├── model/
│   └── batch_model.joblib  # Modelo Batch pre-entrenado (matriz de similitud)
└── requirements.txt        # Dependencias de Python
```

## 📝 Uso en la Interfaz

1.  **Inicialización:** Al iniciar, la aplicación entrena automáticamente el modelo Batch si no existe.
2.  **Verificación:** Observa las recomendaciones iniciales generadas por la Capa de Servicio, basadas solo en los datos históricos del "Usuario de Prueba (ID: 1)".
3.  **Simulación en Tiempo Real:** En la barra lateral (Capa de Velocidad), selecciona un juego y una calificación, y haz clic en **"⭐ Añadir Nueva Calificación"**.
4.  **Actualización Híbrida:** Observa cómo las "Recomendaciones Actualizadas" (Capa de Servicio) cambian instantáneamente, incorporando tu nueva calificación sin necesidad de re-entrenar el modelo Batch completo.
