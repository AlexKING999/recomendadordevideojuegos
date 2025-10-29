import streamlit as st
import pandas as pd
import numpy as np
from joblib import dump, load
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import os

# --- Configuración de la Arquitectura Lambda ---
DATA_PATH = 'data/batch_ratings.csv'
MODEL_PATH = 'model/batch_model.joblib'
GAME_NAMES_PATH = 'data/game_names.csv'
NEW_RATINGS_FILE = 'data/new_ratings.json' # Archivo para simular la Capa de Velocidad

# Crear directorios si no existen
os.makedirs('data', exist_ok=True)
os.makedirs('model', exist_ok=True)

# --- 1. Capa Batch: Entrenamiento del Modelo Histórico ---

def load_data():
    """Carga los datos históricos de calificaciones."""
    # En un caso real, esto cargaría un dataset grande.
    # Aquí cargamos el dataset simulado.
    try:
        ratings_df = pd.read_csv(DATA_PATH)
        return ratings_df
    except FileNotFoundError:
        st.error(f"Archivo de datos no encontrado: {DATA_PATH}")
        return pd.DataFrame(columns=['user_id', 'game_id', 'rating'])

def train_batch_model(ratings_df):
    """
    Entrena el modelo de la Capa Batch (Filtrado Colaborativo basado en ítems).
    Usamos Cosine Similarity en la matriz de utilidad.
    """
    st.info("Iniciando entrenamiento del modelo Batch (Filtrado Colaborativo)...")

    # Crear la matriz de utilidad (User-Item Matrix)
    # Rellenar NaN con 0 para la similitud del coseno
    utility_matrix = ratings_df.pivot_table(
        index='user_id', 
        columns='game_id', 
        values='rating'
    ).fillna(0)

    # Calcular la similitud del coseno entre ítems (juegos)
    item_similarity_df = pd.DataFrame(
        cosine_similarity(utility_matrix.T), 
        index=utility_matrix.columns, 
        columns=utility_matrix.columns
    )
    
    # Guardar el modelo (la matriz de similitud)
    dump(item_similarity_df, MODEL_PATH)
    st.success(f"Modelo Batch entrenado y guardado en: {MODEL_PATH}")
    
    return item_similarity_df

def load_batch_model():
    """Carga el modelo pre-entrenado de la Capa Batch."""
    if os.path.exists(MODEL_PATH):
        return load(MODEL_PATH)
    return None

def load_game_names():
    """Carga los metadatos de los juegos (nombre y género)."""
    try:
        return pd.read_csv(GAME_NAMES_PATH)
    except FileNotFoundError:
        st.error(f"Archivo de nombres de juegos no encontrado: {GAME_NAMES_PATH}")
        return pd.DataFrame(columns=['game_id', 'game_name', 'genre'])

# --- 2. Capa de Velocidad: Captura de Nuevas Calificaciones (Simulación) ---

def get_new_ratings():
    """Simula la obtención de nuevas calificaciones en tiempo real."""
    # En un sistema real, esto leería de Kafka, Kinesis, o una base de datos NoSQL.
    # Aquí usamos el estado de sesión de Streamlit.
    if 'new_ratings' not in st.session_state:
        st.session_state.new_ratings = {}
    return st.session_state.new_ratings

def add_new_rating(game_id, rating):
    """Añade una nueva calificación a la Capa de Velocidad."""
    if 'new_ratings' not in st.session_state:
        st.session_state.new_ratings = {}
    st.session_state.new_ratings[game_id] = rating

# --- 3. Capa de Servicio: Generación Dinámica de Recomendaciones ---

def get_recommendations(user_id, item_similarity_df, n=5):
    """
    Genera recomendaciones combinando datos Batch y Velocidad.
    
    user_id: ID del usuario para el que se recomienda (simulado).
    item_similarity_df: Matriz de similitud de ítems (Capa Batch).
    """
    st.info("Generando recomendaciones en la Capa de Servicio...")

    # 3.1. Obtener Calificaciones del Usuario (Batch + Velocidad)
    
    # Calificaciones Históricas (Simuladas)
    ratings_df = load_data()
    user_ratings = ratings_df[ratings_df['user_id'] == user_id].set_index('game_id')['rating'].to_dict()
    
    # Calificaciones de Velocidad (Nuevas)
    new_ratings = get_new_ratings()
    
    # Combinar: Las calificaciones nuevas sobrescriben las históricas si existen
    all_user_ratings = {**user_ratings, **new_ratings}
    
    if not all_user_ratings:
        st.warning("No hay calificaciones para este usuario (ni históricas ni nuevas).")
        return []

    # 3.2. Calcular Puntuaciones de Recomendación
    
    # Inicializar un diccionario para las puntuaciones de recomendación
    recommendation_scores = {}
    
    # Obtener la lista de juegos calificados por el usuario
    rated_games = set(all_user_ratings.keys())
    
    # Iterar sobre los juegos calificados por el usuario
    for rated_game_id, rating in all_user_ratings.items():
        if rated_game_id in item_similarity_df.index:
            # Obtener la similitud de este juego con todos los demás
            similar_items = item_similarity_df[rated_game_id]
            
            # Ponderar la similitud por la calificación del usuario
            weighted_scores = similar_items * rating
            
            # Sumar las puntuaciones ponderadas
            for game_id, score in weighted_scores.items():
                # No recomendar juegos ya calificados, y asegurar que el juego esté en la matriz de similitud
                if game_id not in rated_games and game_id in item_similarity_df.columns:
                    if game_id not in recommendation_scores:
                        recommendation_scores[game_id] = 0
                    recommendation_scores[game_id] += score

    # 3.3. Normalizar y Ordenar
    
    if not recommendation_scores:
        return []

    # Convertir a DataFrame para fácil manejo
    scores_df = pd.Series(recommendation_scores).reset_index()
    scores_df.columns = ['game_id', 'score']
    
    # Obtener los N juegos mejor clasificados
    top_recommendations = scores_df.sort_values(by='score', ascending=False).head(n)
    
    # Mapear IDs a Nombres (Simulación)
    # En un sistema real, esto se haría con una tabla de metadatos de juegos.
    game_map_df = load_game_names()
    game_map = game_map_df.set_index('game_id')['game_name'].to_dict()
    
    top_recommendations = top_recommendations.merge(game_map_df[['game_id', 'game_name', 'genre']], on='game_id', how='left')

    
    return top_recommendations[['game_name', 'genre', 'score']]

# --- 4. Interfaz Streamlit ---

def main():
    st.set_page_config(
        page_title="Recomendador de Videojuegos (Arquitectura Lambda)", 
        layout="wide"
    )
    
    st.title("🎮 Sistema de Recomendación de Videojuegos")
    st.subheader("Implementación Conceptual de Arquitectura Lambda (Batch + Velocidad)")

    # ----------------------------------------------------------------------
    # Sidebar: Controles y Explicación
    # ----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Controles del Sistema")
        
        # Simulación de la Capa Batch
        st.markdown("### Capa Batch (Histórico)")
        if st.button("🔄 Re-entrenar Modelo Batch"):
            ratings_df = load_data()
            if not ratings_df.empty:
                train_batch_model(ratings_df)
            else:
                st.error("No se pudo cargar el dataset para el re-entrenamiento.")
        
        # Simulación de la Capa de Velocidad
        st.markdown("### Capa de Velocidad (Tiempo Real)")
        st.caption("Simula una nueva calificación de un juego.")
        
        game_map_df = load_game_names()
        game_map = game_map_df.set_index('game_id')['game_name'].to_dict()
        
        # Invertir el mapa para el selector
        game_options = {v: k for k, v in game_map.items()}
        
        selected_game_name = st.selectbox(
            "Selecciona un juego para calificar:",
            list(game_options.keys())
        )
        
        new_rating = st.slider(
            "Tu Calificación (1=Malo, 5=Excelente):",
            min_value=1, max_value=5, value=5, step=1
        )
        
        if st.button("⭐ Añadir Nueva Calificación"):
            game_id = game_options[selected_game_name]
            add_new_rating(game_id, new_rating)
            st.success(f"Calificación de '{selected_game_name}' ({new_rating}) añadida a la Capa de Velocidad.")

        st.markdown("---")
        st.markdown("### Explicación de la Arquitectura")
        st.markdown("""
            Este sistema simula la **Arquitectura Lambda** para un recomendador híbrido:
            
            1.  **Capa Batch:** Entrena un modelo de Filtrado Colaborativo (Similitud de Coseno) con datos históricos.
            2.  **Capa de Velocidad:** Captura nuevas calificaciones (en el estado de sesión de Streamlit).
            3.  **Capa de Servicio:** Combina ambos para generar recomendaciones actualizadas al instante.
        """)
        
    # ----------------------------------------------------------------------
    # Main Content: Recomendaciones
    # ----------------------------------------------------------------------
    
    # Cargar o entrenar el modelo Batch al inicio
    batch_model = load_batch_model()
    if batch_model is None:
        ratings_df = load_data()
        if not ratings_df.empty:
            batch_model = train_batch_model(ratings_df)
        else:
            st.warning("El modelo Batch no está disponible. Por favor, asegúrese de que el archivo de datos existe y re-entrene el modelo.")
            return

    st.markdown("---")
    st.header("📊 Estado del Sistema")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Calificaciones de la Capa de Velocidad (Nuevos Datos)")
        new_ratings = get_new_ratings()
        if new_ratings:
            # Mapear IDs a Nombres para mostrar
            game_map_df = load_game_names()
            game_map = game_map_df.set_index('game_id')['game_name'].to_dict()
            display_ratings = {game_map.get(k, f"Juego ID {k}"): v for k, v in new_ratings.items()}
            st.json(display_ratings)
        else:
            st.info("No hay nuevas calificaciones en la Capa de Velocidad. ¡Añade una en la barra lateral!")

    with col2:
        st.markdown("#### Usuario de Prueba (ID: 1)")
        st.caption("Las recomendaciones se generan para este usuario.")
        
        # Mostrar calificaciones históricas del usuario 1
        ratings_df = load_data()
        user_ratings = ratings_df[ratings_df['user_id'] == 1].set_index('game_id')['rating'].to_dict()
        if user_ratings:
            game_map_df = load_game_names()
            game_map = game_map_df.set_index('game_id')['game_name'].to_dict()
            display_ratings = {game_map.get(k, f"Juego ID {k}"): v for k, v in user_ratings.items()}
            st.json(display_ratings)
        else:
            st.warning("No se encontraron calificaciones históricas para el Usuario 1.")

    st.markdown("---")
    st.header("✨ Recomendaciones Actualizadas (Capa de Servicio)")
    
    # Generar y mostrar recomendaciones para el Usuario 1
    recommendations_df = get_recommendations(user_id=1, item_similarity_df=batch_model, n=10)
    
    if not recommendations_df.empty:
        # Formatear el score para mejor visualización
        recommendations_df = recommendations_df.rename(columns={'game_name': 'Juego Recomendado', 'genre': 'Género', 'score': 'Puntuación'})
        recommendations_df['Puntuación'] = recommendations_df['Puntuación'].apply(lambda x: f"{x:.2f}")
        
        st.dataframe(
            recommendations_df[['Juego Recomendado', 'Género', 'Puntuación']],
            hide_index=True,
            use_container_width=True
        )
        
        st.markdown("""
            **Nota sobre la Capa de Servicio:**
            La lista de arriba es el resultado de combinar:
            1.  La similitud precalculada de la **Capa Batch** (qué juegos son similares entre sí).
            2.  Las calificaciones del usuario (históricas + las **nuevas de la Capa de Velocidad**).
            
            Si añades una nueva calificación en la barra lateral, la lista de recomendaciones se **actualizará inmediatamente** al recalcularse la Capa de Servicio.
        """)
    else:
        st.warning("No se pudieron generar recomendaciones. Asegúrate de que el modelo Batch esté entrenado.")

if __name__ == '__main__':
    # Asegurarse de que el archivo de datos existe antes de intentar cargarlo
    if not os.path.exists(DATA_PATH):
        st.error(f"El archivo de datos '{DATA_PATH}' no existe. Por favor, créalo.")
    else:
        main()

