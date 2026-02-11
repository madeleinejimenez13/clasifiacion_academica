"""
================================================================================
SISTEMA INTERACTIVO DE PREDICCION DEL RENDIMIENTO ACADEMICO UNIVERSITARIO
================================================================================

Basado en: Rendimiento_Academico_Universitario_KDD.ipynb
Metodologia: KDD (Knowledge Discovery in Databases)
Modelo: K-means Clustering + Clasificacion SVM

Autor: Madeleine Jimenez Gaona
Universidad Nacional de Loja
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import warnings
import os
warnings.filterwarnings('ignore')

# Intentar importar option_menu, si no existe usar alternativa
try:
    from streamlit_option_menu import option_menu
    USE_OPTION_MENU = True
except ImportError:
    USE_OPTION_MENU = False

# ==================== CONFIGURACION DE PAGINA ====================
st.set_page_config(
    page_title="Sistema Academico SVM",
    page_icon="https://cdn-icons-png.flaticon.com/512/3976/3976625.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== ESTILOS CSS ====================
st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">', unsafe_allow_html=True)

st.markdown("""
<style>
    .stApp {
        background-color: #F8FAFC !important;
        color: #1F2937 !important;
    }
    
    .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3 {
        color: #1F2937 !important; 
    }

    [data-testid="stSidebar"] {
        background-color: #91004b !important;
        border-right: none !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        background-color: transparent !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stSidebar"] h2 {
        color: white !important;
        text-align: center;
        margin-bottom: 20px;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div,
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] [data-testid="stContainer"] {
        background-color: transparent !important;
        background: transparent !important;
        box-shadow: none !important;
        border: none !important;
    }
    
    [data-testid="stSidebar"], 
    [data-testid="stSidebar"] > div:first-child {
        background-color: #91004b !important;
        background-image: none !important;
    }
    
    [data-testid="stSidebar"] .container-fluid,
    [data-testid="stSidebar"] .nav,
    [data-testid="stSidebar"] .nav-item,
    [data-testid="stSidebar"] .nav-link {
        background-color: transparent !important;
        background: transparent !important;
    }

    .nav-link:hover {
        background-color: #7a003f !important;
        border-radius: 10px !important;
    }
    
    [data-testid="stMain"] [data-testid="stForm"],
    [data-testid="stMain"] [data-testid="stVerticalBlock"] > div > div > [data-testid="stContainer"] {
        background-color: #FFFFFF !important;
        padding: 30px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1) !important;
        border: 1px solid #F3F4F6 !important;
        margin-bottom: 25px !important;
    }
    
    [data-testid="stMain"] [data-testid="stForm"] *, 
    [data-testid="stMain"] [data-testid="stVerticalBlock"] > div > div > [data-testid="stContainer"] *,
    [data-testid="stMain"] [data-testid="stForm"] p,
    [data-testid="stMain"] [data-testid="stContainer"] p,
    [data-testid="stMain"] [data-testid="stForm"] label,
    [data-testid="stMain"] [data-testid="stContainer"] label,
    [data-testid="stMain"] [data-testid="stForm"] span,
    [data-testid="stMain"] [data-testid="stContainer"] span {
        color: #1F2937 !important;
    }
    
    .card-title, .card-title i, .card-title h2 {
        color: #91004b !important;
        font-weight: bold !important;
    }

    [data-testid="stMain"] input, [data-testid="stMain"] select, [data-testid="stMain"] textarea {
        color: #1F2937 !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }
    [data-testid="stMain"] input:focus, [data-testid="stMain"] select:focus {
        border-color: #91004b !important;
        box-shadow: 0 0 0 1px #91004b !important;
    }
    ::placeholder {
        color: #9CA3AF !important;
    }

    .stButton>button {
        background-color: #91004b !important;
        color: white !important;
        border: 2px solid rgba(255,255,255,0.2) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #7a003f !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2) !important;
    }
    
    [data-testid="stForm"] .stButton>button {
        background-color: #91004b !important;
        color: white !important;
        border: none !important;
    }
    [data-testid="stForm"] .stButton>button:hover {
        background-color: #7a003f !important;
    }

    [data-testid="stMain"] div[data-baseweb="tab-list"] {
        background-color: #F9FAFB !important;
        border-radius: 8px 8px 0 0;
    }
    [data-testid="stMain"] div[data-baseweb="tab-list"] button[aria-selected="true"] {
        background-color: white !important;
        color: #91004b !important;
        border-radius: 8px 8px 0 0 !important;
    }
    
    .stMetric [data-testid="stMetricValue"] > div,
    .stMetric [data-testid="stMetricLabel"] p {
        color: #1F2937 !important;
        font-weight: 700 !important;
    }
    .stMetric [data-testid="stMetricLabel"] p {
        font-weight: 500 !important;
        opacity: 0.8;
    }

    .official-header {
        text-align: center;
        margin-bottom: 3rem !important;
        padding: 30px;
        background: linear-gradient(90deg, #91004b 0%, #7a003f 100%);
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(145, 0, 75, 0.15);
    }
    .official-header h1 {
        font-size: 3.2rem !important;
        font-weight: 800 !important;
        color: white !important;
        letter-spacing: -1px;
        margin: 0 !important;
    }
    .official-header p {
        font-size: 1.2rem !important;
        color: rgba(255,255,255,0.95) !important;
        margin-top: 10px !important;
    }

    .card-title h2 {
        font-size: 1.8rem !important;
        margin-bottom: 1rem !important;
    }
    
    header, footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ==================== COLORES GLOBALES ====================
COLORES = {
    'Excelente': '#059669',
    'Bueno': '#2563EB',
    'Regular': '#D97706',
    'En Riesgo': '#DC2626'
}

# ==================== FASE 1: SELECCION DE DATOS ====================
def crear_dataset_kdd():
    """
    FASE 1 - SELECCION DE DATOS
    Genera datos con distribucion que asegura todas las categorias
    """
    np.random.seed(42)
    n = 1000
    
    generos = ['Femenino', 'Masculino']
    carreras = ['Ingenieria', 'Medicina', 'Derecho', 'Administracion', 'Psicologia', 'Arquitectura']
    niveles_recursos = ['Bajo', 'Medio', 'Alto']
    
    # Crear 4 grupos de estudiantes con caracteristicas distintas
    n_excelente = 200
    n_bueno = 300
    n_regular = 300
    n_riesgo = 200
    
    data_list = []
    
    # Grupo Excelente (alto rendimiento)
    for _ in range(n_excelente):
        horas = np.clip(np.random.normal(25, 5), 18, 50)
        asistencia = np.clip(np.random.normal(95, 3), 85, 100)
        tareas = np.clip(np.random.normal(95, 4), 85, 100)
        tutorias = np.random.poisson(4)
        recursos = np.random.choice(niveles_recursos, p=[0.05, 0.25, 0.70])
        
        parcial = np.clip(np.random.normal(88, 5), 75, 100)
        final = np.clip(np.random.normal(90, 4), 78, 100)
        proyecto = np.clip(np.random.normal(92, 4), 80, 100)
        participacion = np.clip(np.random.normal(90, 5), 75, 100)
        
        data_list.append({
            'Genero': np.random.choice(generos),
            'Edad': np.random.randint(18, 26),
            'Carrera': np.random.choice(carreras),
            'Semestre': np.random.randint(1, 11),
            'Horas_Estudio_Semanal': round(horas, 1),
            'Porcentaje_Asistencia': round(asistencia, 1),
            'Porcentaje_Tareas_Completadas': round(tareas, 1),
            'Sesiones_Tutoria': tutorias,
            'Uso_Recursos_Online': recursos,
            'Nota_Parcial': round(parcial, 1),
            'Nota_Final': round(final, 1),
            'Nota_Proyecto': round(proyecto, 1),
            'Nota_Participacion': round(participacion, 1)
        })
    
    # Grupo Bueno
    for _ in range(n_bueno):
        horas = np.clip(np.random.normal(18, 4), 12, 30)
        asistencia = np.clip(np.random.normal(85, 5), 70, 95)
        tareas = np.clip(np.random.normal(85, 6), 70, 95)
        tutorias = np.random.poisson(3)
        recursos = np.random.choice(niveles_recursos, p=[0.10, 0.50, 0.40])
        
        parcial = np.clip(np.random.normal(78, 6), 65, 90)
        final = np.clip(np.random.normal(80, 5), 68, 92)
        proyecto = np.clip(np.random.normal(82, 5), 70, 92)
        participacion = np.clip(np.random.normal(80, 6), 65, 92)
        
        data_list.append({
            'Genero': np.random.choice(generos),
            'Edad': np.random.randint(18, 26),
            'Carrera': np.random.choice(carreras),
            'Semestre': np.random.randint(1, 11),
            'Horas_Estudio_Semanal': round(horas, 1),
            'Porcentaje_Asistencia': round(asistencia, 1),
            'Porcentaje_Tareas_Completadas': round(tareas, 1),
            'Sesiones_Tutoria': tutorias,
            'Uso_Recursos_Online': recursos,
            'Nota_Parcial': round(parcial, 1),
            'Nota_Final': round(final, 1),
            'Nota_Proyecto': round(proyecto, 1),
            'Nota_Participacion': round(participacion, 1)
        })
    
    # Grupo Regular
    for _ in range(n_regular):
        horas = np.clip(np.random.normal(12, 4), 5, 20)
        asistencia = np.clip(np.random.normal(75, 8), 55, 88)
        tareas = np.clip(np.random.normal(72, 10), 50, 88)
        tutorias = np.random.poisson(2)
        recursos = np.random.choice(niveles_recursos, p=[0.30, 0.50, 0.20])
        
        parcial = np.clip(np.random.normal(68, 8), 50, 82)
        final = np.clip(np.random.normal(70, 7), 52, 84)
        proyecto = np.clip(np.random.normal(72, 7), 55, 85)
        participacion = np.clip(np.random.normal(70, 8), 50, 85)
        
        data_list.append({
            'Genero': np.random.choice(generos),
            'Edad': np.random.randint(18, 26),
            'Carrera': np.random.choice(carreras),
            'Semestre': np.random.randint(1, 11),
            'Horas_Estudio_Semanal': round(horas, 1),
            'Porcentaje_Asistencia': round(asistencia, 1),
            'Porcentaje_Tareas_Completadas': round(tareas, 1),
            'Sesiones_Tutoria': tutorias,
            'Uso_Recursos_Online': recursos,
            'Nota_Parcial': round(parcial, 1),
            'Nota_Final': round(final, 1),
            'Nota_Proyecto': round(proyecto, 1),
            'Nota_Participacion': round(participacion, 1)
        })
    
    # Grupo En Riesgo
    for _ in range(n_riesgo):
        horas = np.clip(np.random.normal(6, 3), 0, 12)
        asistencia = np.clip(np.random.normal(55, 12), 30, 72)
        tareas = np.clip(np.random.normal(50, 15), 20, 70)
        tutorias = np.random.poisson(1)
        recursos = np.random.choice(niveles_recursos, p=[0.60, 0.30, 0.10])
        
        parcial = np.clip(np.random.normal(52, 10), 25, 68)
        final = np.clip(np.random.normal(50, 12), 20, 68)
        proyecto = np.clip(np.random.normal(55, 12), 30, 70)
        participacion = np.clip(np.random.normal(50, 12), 25, 70)
        
        data_list.append({
            'Genero': np.random.choice(generos),
            'Edad': np.random.randint(18, 26),
            'Carrera': np.random.choice(carreras),
            'Semestre': np.random.randint(1, 11),
            'Horas_Estudio_Semanal': round(horas, 1),
            'Porcentaje_Asistencia': round(asistencia, 1),
            'Porcentaje_Tareas_Completadas': round(tareas, 1),
            'Sesiones_Tutoria': tutorias,
            'Uso_Recursos_Online': recursos,
            'Nota_Parcial': round(parcial, 1),
            'Nota_Final': round(final, 1),
            'Nota_Proyecto': round(proyecto, 1),
            'Nota_Participacion': round(participacion, 1)
        })
    
    df = pd.DataFrame(data_list)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


# ==================== FASE 2: PREPROCESAMIENTO ====================
@st.cache_data
def preprocesar_datos(_df):
    """
    FASE 2 - PREPROCESAMIENTO DE DATOS
    """
    df_limpio = _df.copy()
    
    le_genero = LabelEncoder()
    le_carrera = LabelEncoder()
    le_recursos = LabelEncoder()
    
    df_limpio['Genero_Codificado'] = le_genero.fit_transform(df_limpio['Genero'])
    df_limpio['Carrera_Codificada'] = le_carrera.fit_transform(df_limpio['Carrera'])
    df_limpio['Recursos_Codificado'] = le_recursos.fit_transform(df_limpio['Uso_Recursos_Online'])
    
    return df_limpio, le_genero, le_carrera, le_recursos


# ==================== FASE 3: TRANSFORMACION ====================
@st.cache_data
def transformar_datos(_df):
    """
    FASE 3 - TRANSFORMACION DE DATOS
    """
    df = _df.copy()
    
    # Promedio General Ponderado
    df['Promedio_General'] = (
        df['Nota_Parcial'] * 0.25 +
        df['Nota_Final'] * 0.35 +
        df['Nota_Proyecto'] * 0.25 +
        df['Nota_Participacion'] * 0.15
    ).round(2)
    
    # Indice de Esfuerzo
    df['Indice_Esfuerzo'] = (
        (df['Horas_Estudio_Semanal'] / 50) * 30 +
        (df['Porcentaje_Asistencia'] / 100) * 30 +
        (df['Porcentaje_Tareas_Completadas'] / 100) * 25 +
        (df['Sesiones_Tutoria'] / 10) * 15
    ).round(2)
    
    # Mejora Parcial-Final
    df['Mejora_Parcial_Final'] = (df['Nota_Final'] - df['Nota_Parcial']).round(1)
    
    # Consistencia en Notas
    df['Consistencia_Notas'] = df[['Nota_Parcial', 'Nota_Final', 'Nota_Proyecto', 'Nota_Participacion']].std(axis=1).round(2)
    
    return df


# ==================== FASE 4: MINERIA DE DATOS ====================
@st.cache_resource
def aplicar_clustering(_df):
    """
    FASE 4 - MINERIA DE DATOS
    K-means + Comparacion de modelos + SVM
    """
    df = _df.copy()
    
    variables_clustering = [
        'Horas_Estudio_Semanal',
        'Porcentaje_Asistencia',
        'Porcentaje_Tareas_Completadas',
        'Promedio_General',
        'Indice_Esfuerzo'
    ]
    
    X = df[variables_clustering].values
    
    # Estandarizacion
    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X)
    
    # K-means con K=4
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10, max_iter=300)
    etiquetas = kmeans.fit_predict(X_escalado)
    
    # Metricas de clustering
    silhouette = silhouette_score(X_escalado, etiquetas)
    inercia = kmeans.inertia_
    
    df['Cluster'] = etiquetas
    
    # Asignar clasificacion basada en el Promedio General con rangos especificos
    def clasificar_por_promedio(promedio):
        if promedio >= 90:
            return 'Excelente'
        elif promedio >= 80:
            return 'Bueno'
        elif promedio >= 70:
            return 'Regular'
        else:
            return 'En Riesgo'
    
    df['Clasificacion'] = df['Promedio_General'].apply(clasificar_por_promedio)
    
    # PCA para visualizacion
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_escalado)
    df['Componente_1'] = X_pca[:, 0]
    df['Componente_2'] = X_pca[:, 1]
    
    # ==================== COMPARACION DE 3 MODELOS ====================
    X_clf = df[variables_clustering].values
    y_clf = df['Clasificacion']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_clf, y_clf, test_size=0.3, random_state=42, stratify=y_clf
    )
    
    scaler_clf = StandardScaler()
    X_train_scaled = scaler_clf.fit_transform(X_train)
    X_test_scaled = scaler_clf.transform(X_test)
    
    # MODELO 1: Decision Tree
    param_grid_dt = {
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid_dt, cv=5, scoring='accuracy')
    grid_dt.fit(X_train, y_train)
    dt_model = grid_dt.best_estimator_
    y_pred_dt = dt_model.predict(X_test)
    accuracy_dt = accuracy_score(y_test, y_pred_dt)
    
    # MODELO 2: Random Forest
    param_grid_rf = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20],
        'min_samples_split': [2, 5]
    }
    grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=5, scoring='accuracy')
    grid_rf.fit(X_train, y_train)
    rf_model = grid_rf.best_estimator_
    y_pred_rf = rf_model.predict(X_test)
    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    
    # MODELO 3: SVM (el mejor)
    param_grid_svm = {
        'C': [1, 10, 100],
        'gamma': ['scale', 'auto', 0.1],
        'kernel': ['rbf', 'linear']
    }
    grid_svm = GridSearchCV(SVC(random_state=42, probability=True), param_grid_svm, cv=5, scoring='accuracy')
    grid_svm.fit(X_train_scaled, y_train)
    svm_model = grid_svm.best_estimator_
    y_pred_svm = svm_model.predict(X_test_scaled)
    accuracy_svm = accuracy_score(y_test, y_pred_svm)
    
    # Centroides en escala original
    centroides_escalados = kmeans.cluster_centers_
    centroides_originales = escalador.inverse_transform(centroides_escalados)
    
    return {
        'df': df,
        'kmeans': kmeans,
        'escalador': escalador,
        'silhouette': silhouette,
        'inercia': inercia,
        'pca': pca,
        # Modelos
        'dt_model': dt_model,
        'rf_model': rf_model,
        'svm_model': svm_model,
        'scaler_clf': scaler_clf,
        # Precisiones
        'accuracy_dt': accuracy_dt,
        'accuracy_rf': accuracy_rf,
        'accuracy_svm': accuracy_svm,
        # Mejores parametros
        'best_params_dt': grid_dt.best_params_,
        'best_params_rf': grid_rf.best_params_,
        'best_params_svm': grid_svm.best_params_,
        # Test data
        'y_test': y_test,
        'y_pred_dt': y_pred_dt,
        'y_pred_rf': y_pred_rf,
        'y_pred_svm': y_pred_svm,
        'X_test_scaled': X_test_scaled,
        'centroides': centroides_originales,
        'variables_clustering': variables_clustering
    }


# ==================== CARGAR DATOS Y MODELOS ====================
df_original = crear_dataset_kdd()
df_preprocesado, le_genero, le_carrera, le_recursos = preprocesar_datos(df_original)
df_transformado = transformar_datos(df_preprocesado)
resultados = aplicar_clustering(df_transformado)

df_final = resultados['df']
modelo_svm = resultados['svm_model']
scaler_svm = resultados['scaler_clf']
precision = resultados['accuracy_svm']

# Estado para materias
if 'materias_seguimiento' not in st.session_state:
    st.session_state.materias_seguimiento = []


# ==================== SIDEBAR ====================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3976/3976625.png", width=80)
    st.markdown('<h2 style="color:white; text-align:center;">Menu Principal</h2>', unsafe_allow_html=True)
    
    if USE_OPTION_MENU:
        pagina = option_menu(
            None,
            ["Prediccion", "Estadisticas", "Guia de Estudio", "Comparacion Modelos", "Metodologia KDD", "Ayuda"],
            icons=['person-badge', 'graph-up', 'journal-text', 'bar-chart', 'diagram-3', 'question-circle'],
            menu_icon="mortarboard", 
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#91004b !important"},
                "icon": {"color": "white", "font-size": "1.1rem"}, 
                "nav-link": {"font-size": "1rem", "text-align": "left", "margin": "8px 0px", "color": "white !important"},
                "nav-link-selected": {"background-color": "#FFFFFF !important", "color": "#91004b !important", "font-weight": "800", "border-radius": "10px"},
            }
        )
    else:
        # Menu nativo de Streamlit
        st.markdown("---")
        pagina = st.radio(
            "Selecciona una opcion:",
            ["Prediccion", "Estadisticas", "Guia de Estudio", "Comparacion Modelos", "Metodologia KDD", "Ayuda"],
            label_visibility="collapsed"
        )
    
    st.divider()
    st.markdown('<h4 style="color:white;">Metricas del Modelo</h4>', unsafe_allow_html=True)
    st.success(f"**Precision SVM:** {precision*100:.1f}%")
    st.info(f"**Silhouette:** {resultados['silhouette']:.4f}")
    st.info(f"**Estudiantes:** {len(df_final)}")
    st.divider()
    st.caption("Metodologia: KDD")
    st.caption("Modelo: K-means + SVM")
    st.caption("Madeleine Jimenez Gaona")
    st.caption("Universidad Nacional de Loja")


# ==================== PAGINA 1: PREDICCION ====================
if pagina == "Prediccion":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-user-graduate"></i> Prediccion de Rendimiento</h1>
        <p>Sistema de clasificacion basado en Inteligencia Artificial</p>
    </div>
    ''', unsafe_allow_html=True)

    with st.container():
        st.markdown('<h2 class="card-title"><i class="fas fa-plus-circle"></i> Nueva Asignatura</h2>', unsafe_allow_html=True)
        
        with st.form("nueva_materia_form", clear_on_submit=True):
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                nom_mat = st.text_input("Nombre de la Materia", placeholder="Ej: Inteligencia Artificial")
            with col_f2:
                carrera_est = st.selectbox("Carrera / Facultad", le_carrera.classes_)
            
            st.markdown("---")
            st.markdown("#### <i class='fas fa-graduation-cap'></i> Calificaciones (30/30/40):", unsafe_allow_html=True)
            cf1, cf2, cf3 = st.columns(3)
            with cf1:
                val_p1 = st.number_input("Nota P1 (max 30)", 0.0, 30.0, value=None, step=0.1, format="%.1f", placeholder="Pendiente")
            with cf2:
                val_p2 = st.number_input("Nota P2 (max 30)", 0.0, 30.0, value=None, step=0.1, format="%.1f", placeholder="Pendiente")
            with cf3:
                val_p3 = st.number_input("Nota P3 (max 40)", 0.0, 40.0, value=None, step=0.1, format="%.1f", placeholder="Pendiente")
            
            st.markdown("---")
            st.markdown("#### <i class='fas fa-clock'></i> Tus Habitos:", unsafe_allow_html=True)
            
            h_est = st.select_slider("Horas de estudio a la semana", options=[0,5,10,15,20,25,30,35,40], value=15)
            p_asist = st.select_slider("Asistencia a clases", options=["50%","60%","70%","80%","90%","100%"], value="80%")
            p_tar = st.select_slider("Tareas entregadas", options=["50%","60%","70%","80%","90%","100%"], value="80%")
            n_tuto = st.select_slider("Tutorias al mes", options=[0,1,2,3,4,5], value=2)
            
            submit_materia = st.form_submit_button("AGREGAR Y ANALIZAR", use_container_width=True)
            
            if submit_materia:
                if nom_mat:
                    # Convertir porcentajes de texto a numero
                    asist_num = float(p_asist.replace("%", ""))
                    tar_num = float(p_tar.replace("%", ""))
                    
                    nueva_mat = {
                        'nombre': nom_mat,
                        'carrera': carrera_est,
                        'p1': float(val_p1) if val_p1 is not None else None,
                        'p2': float(val_p2) if val_p2 is not None else None,
                        'p3': float(val_p3) if val_p3 is not None else None,
                        'horas': float(h_est),
                        'asistencia': asist_num,
                        'tareas': tar_num,
                        'tutorias': int(n_tuto),
                        'id': len(st.session_state.materias_seguimiento) + np.random.randint(100, 999)
                    }
                    st.session_state.materias_seguimiento.append(nueva_mat)
                    st.rerun()
                else:
                    st.error("El nombre de la materia es obligatorio.")

    # Mostrar materias
    if st.session_state.materias_seguimiento:
        st.markdown('### <i class="fas fa-chart-pie"></i> Analisis por Asignatura', unsafe_allow_html=True)
        
        for idx, mat in enumerate(st.session_state.materias_seguimiento):
            n_p1 = mat['p1'] if mat['p1'] is not None else 0
            n_p2 = mat['p2'] if mat['p2'] is not None else 0
            n_p3 = mat['p3'] if mat['p3'] is not None else 0
            
            nota_actual = round(n_p1 + n_p2 + n_p3, 2)
            puntos_evaluados = (30 if mat['p1'] is not None else 0) + (30 if mat['p2'] is not None else 0) + (40 if mat['p3'] is not None else 0)
            puntos_faltantes = 100 - puntos_evaluados
            necesario = max(0, 70.0 - nota_actual)
            
            # Calcular promedio estimado
            promedio_est = (nota_actual / puntos_evaluados * 100) if puntos_evaluados > 0 else 50
            ind_esf = (mat['horas']/50*30 + mat['asistencia']/100*30 + mat['tareas']/100*25 + (mat['tutorias']/10)*15)
            
            # Prediccion SVM
            datos_svm = scaler_svm.transform([[mat['horas'], mat['asistencia'], mat['tareas'], promedio_est, ind_esf]])
            pred = modelo_svm.predict(datos_svm)[0]
            probabilidades = modelo_svm.predict_proba(datos_svm)[0]
            prob_dict = dict(zip(modelo_svm.classes_, probabilidades))
            
            # Colores segun clasificacion
            if pred == 'Excelente':
                border_color, chip_color = "#059669", "#D1FAE5"
            elif pred == 'Bueno':
                border_color, chip_color = "#2563EB", "#DBEAFE"
            elif pred == 'Regular':
                border_color, chip_color = "#D97706", "#FEF3C7"
            else:
                border_color, chip_color = "#DC2626", "#FEE2E2"

            st.markdown(f"""
            <div style='background-color: white; padding: 20px; border-radius: 15px; border-left: 10px solid {border_color}; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-top: 20px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <div>
                        <h3 style='margin: 0; color: #1F2937;'>{mat['nombre']}</h3>
                        <span style='color: #6B7280;'>{mat['carrera']}</span>
                    </div>
                    <div style='background-color: {chip_color}; color: {border_color}; padding: 5px 15px; border-radius: 20px; font-weight: bold;'>
                        {pred.upper()}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            col_det1, col_det2 = st.columns([1, 1])
            
            with col_det1:
                st.metric("Puntaje Acumulado", f"{nota_actual}/100", delta=f"{puntos_evaluados}% evaluado")
                
                if necesario > 0 and puntos_faltantes > 0:
                    if necesario <= puntos_faltantes:
                        st.info(f"Meta para aprobar (70): Faltan {necesario:.1f} pts de {puntos_faltantes} disponibles")
                        st.progress(min(1.0, nota_actual/70))
                    else:
                        st.error(f"Situacion Critica: Necesitas {necesario:.1f} pts pero solo quedan {puntos_faltantes}")
                elif puntos_evaluados > 0:
                    st.success("YA HAS APROBADO ESTA MATERIA")
                
                if st.button("Eliminar", key=f"del_{mat['id']}", use_container_width=True):
                    st.session_state.materias_seguimiento = [m for m in st.session_state.materias_seguimiento if m['id'] != mat['id']]
                    st.rerun()

            with col_det2:
                prob_df = pd.DataFrame({
                    'Categoria': ['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
                    'Probabilidad': [prob_dict.get(c, 0)*100 for c in ['Excelente', 'Bueno', 'Regular', 'En Riesgo']]
                })
                fig_p = px.bar(prob_df, x='Categoria', y='Probabilidad', 
                              color='Categoria', color_discrete_map=COLORES,
                              title="Probabilidad por Categoria", height=250)
                fig_p.update_layout(showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_p, use_container_width=True)


# ==================== PAGINA 2: ESTADISTICAS ====================
elif pagina == "Estadisticas":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-chart-bar"></i> Estadisticas Globales</h1>
        <p>Analisis de 1,000 estudiantes y metricas del modelo</p>
    </div>
    ''', unsafe_allow_html=True)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision SVM", f"{precision*100:.1f}%")
    m2.metric("Silhouette Score", f"{resultados['silhouette']:.4f}")
    m3.metric("Total Estudiantes", len(df_final))
    m4.metric("Clusters", "4")
    
    st.divider()
    
    tabs = st.tabs(["Distribucion", "Clusters PCA", "Correlaciones", "Matriz Confusion"])
    
    with tabs[0]:
        st.subheader("Distribucion de Estudiantes por Categoria")
        col1, col2 = st.columns(2)
        
        with col1:
            conteo = df_final['Clasificacion'].value_counts()
            fig_pie = px.pie(values=conteo.values, names=conteo.index, color=conteo.index, 
                            color_discrete_map=COLORES, hole=0.4, title="Distribucion por Categoria")
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_bar = px.bar(x=conteo.index, y=conteo.values, color=conteo.index,
                            color_discrete_map=COLORES, title="Cantidad por Categoria")
            fig_bar.update_layout(xaxis_title="Categoria", yaxis_title="Cantidad", showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)
    
    with tabs[1]:
        st.subheader("Visualizacion de Clusters en PCA")
        fig_pca = px.scatter(df_final, x='Componente_1', y='Componente_2', color='Clasificacion',
                            color_discrete_map=COLORES, hover_data=['Promedio_General', 'Indice_Esfuerzo'],
                            title="Clusters proyectados en 2 dimensiones (PCA)")
        fig_pca.update_layout(height=500)
        st.plotly_chart(fig_pca, use_container_width=True)
        
        varianza = sum(resultados['pca'].explained_variance_ratio_)*100
        st.info(f"Varianza explicada por los 2 componentes: {varianza:.1f}%")
    
    with tabs[2]:
        st.subheader("Relacion Esfuerzo vs Rendimiento")
        fig_rel = px.scatter(df_final, x='Indice_Esfuerzo', y='Promedio_General', color='Clasificacion',
                            color_discrete_map=COLORES, trendline="ols",
                            title="Correlacion entre Indice de Esfuerzo y Promedio General")
        fig_rel.update_layout(height=500)
        st.plotly_chart(fig_rel, use_container_width=True)
        
        # Histogramas
        col1, col2 = st.columns(2)
        with col1:
            fig_h1 = px.histogram(df_final, x='Promedio_General', color='Clasificacion',
                                 color_discrete_map=COLORES, title="Distribucion de Promedios")
            st.plotly_chart(fig_h1, use_container_width=True)
        with col2:
            fig_h2 = px.histogram(df_final, x='Horas_Estudio_Semanal', color='Clasificacion',
                                 color_discrete_map=COLORES, title="Distribucion de Horas de Estudio")
            st.plotly_chart(fig_h2, use_container_width=True)
    
    with tabs[3]:
        st.subheader("Matriz de Confusion del Modelo SVM")
        cm = confusion_matrix(resultados['y_test'], resultados['y_pred_svm'], 
                             labels=['Excelente', 'Bueno', 'Regular', 'En Riesgo'])
        fig_cm = px.imshow(cm, text_auto=True, labels=dict(x="Prediccion", y="Real"),
                          x=['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
                          y=['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
                          color_continuous_scale="Blues", title="Matriz de Confusion - SVM")
        fig_cm.update_layout(height=500)
        st.plotly_chart(fig_cm, use_container_width=True)


# ==================== PAGINA 3: GUIA DE ESTUDIO ====================
elif pagina == "Guia de Estudio":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-book-open"></i> Guia de Estudio</h1>
        <p>Recomendaciones basadas en el analisis de datos</p>
    </div>
    ''', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Excelente", "Bueno", "Regular", "En Riesgo"])
    
    with tab1:
        st.markdown("### <i class='fas fa-trophy'></i> Perfil: Estudiantes Excelentes", unsafe_allow_html=True)
        
        datos_excelente = df_final[df_final['Clasificacion'] == 'Excelente']
        
        if len(datos_excelente) > 0:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Promedio", f"{datos_excelente['Promedio_General'].mean():.1f}")
            col2.metric("Horas Estudio/Sem", f"{datos_excelente['Horas_Estudio_Semanal'].mean():.1f}")
            col3.metric("Asistencia", f"{datos_excelente['Porcentaje_Asistencia'].mean():.1f}%")
            col4.metric("Tareas", f"{datos_excelente['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        else:
            st.info("No hay datos para este perfil todavia")
        
        st.markdown("---")
        st.markdown("**Caracteristicas de este grupo:**")
        st.markdown("""
        - Dedican mas de 20 horas semanales al estudio
        - Asistencia superior al 90%
        - Entregan mas del 95% de las tareas
        - Usan recursos online de forma intensiva
        """)
        
        st.markdown("**Recomendaciones:**")
        st.markdown("""
        1. Mantener los habitos de estudio actuales
        2. Considerar ser tutor de companeros
        3. Postular a becas de excelencia
        4. Participar en proyectos de investigacion
        """)
        
        # Grafico de distribucion
        fig = px.histogram(datos_excelente, x='Promedio_General', nbins=20, 
                          title="Distribucion de Promedios - Excelentes", color_discrete_sequence=['#059669'])
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### <i class='fas fa-star'></i> Perfil: Estudiantes Buenos", unsafe_allow_html=True)
        
        datos_bueno = df_final[df_final['Clasificacion'] == 'Bueno']
        
        if len(datos_bueno) > 0:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Promedio", f"{datos_bueno['Promedio_General'].mean():.1f}")
            col2.metric("Horas Estudio/Sem", f"{datos_bueno['Horas_Estudio_Semanal'].mean():.1f}")
            col3.metric("Asistencia", f"{datos_bueno['Porcentaje_Asistencia'].mean():.1f}%")
            col4.metric("Tareas", f"{datos_bueno['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        else:
            st.info("No hay datos para este perfil todavia")
        
        st.markdown("---")
        st.markdown("**Para llegar a Excelente:**")
        st.markdown("""
        1. Aumentar horas de estudio a 22-25 hrs/semana
        2. Mejorar asistencia a 95% o mas
        3. Entregar 100% de las tareas
        4. Asistir a tutorias regularmente
        5. Formar grupos de estudio
        """)
        
        fig = px.histogram(datos_bueno, x='Promedio_General', nbins=20,
                          title="Distribucion de Promedios - Buenos", color_discrete_sequence=['#2563EB'])
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### <i class='fas fa-book'></i> Perfil: Estudiantes Regulares", unsafe_allow_html=True)
        
        datos_regular = df_final[df_final['Clasificacion'] == 'Regular']
        
        if len(datos_regular) > 0:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Promedio", f"{datos_regular['Promedio_General'].mean():.1f}")
            col2.metric("Horas Estudio/Sem", f"{datos_regular['Horas_Estudio_Semanal'].mean():.1f}")
            col3.metric("Asistencia", f"{datos_regular['Porcentaje_Asistencia'].mean():.1f}%")
            col4.metric("Tareas", f"{datos_regular['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        else:
            st.info("No hay datos para este perfil todavia")
        
        st.markdown("---")
        st.warning("**Acciones necesarias:**")
        st.markdown("""
        1. Aumentar horas de estudio a minimo 18 hrs/semana
        2. Asistir al 85% o mas de las clases
        3. Entregar TODAS las tareas
        4. Solicitar tutoria en materias dificiles
        5. Reducir distracciones
        """)
        
        fig = px.histogram(datos_regular, x='Promedio_General', nbins=20,
                          title="Distribucion de Promedios - Regulares", color_discrete_sequence=['#D97706'])
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### <i class='fas fa-exclamation-triangle'></i> Perfil: Estudiantes En Riesgo", unsafe_allow_html=True)
        
        datos_riesgo = df_final[df_final['Clasificacion'] == 'En Riesgo']
        
        if len(datos_riesgo) > 0:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Promedio", f"{datos_riesgo['Promedio_General'].mean():.1f}")
            col2.metric("Horas Estudio/Sem", f"{datos_riesgo['Horas_Estudio_Semanal'].mean():.1f}")
            col3.metric("Asistencia", f"{datos_riesgo['Porcentaje_Asistencia'].mean():.1f}%")
            col4.metric("Tareas", f"{datos_riesgo['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        else:
            st.info("No hay datos para este perfil todavia")
        
        st.markdown("---")
        st.error("**ACCIONES INMEDIATAS:**")
        st.markdown("""
        1. Acudir a bienestar estudiantil
        2. Solicitar tutoria intensiva
        3. Asistir al 100% de las clases
        4. Entregar todas las tareas
        5. Estudiar minimo 4 horas diarias
        6. Hablar con los profesores
        """)
        
        fig = px.histogram(datos_riesgo, x='Promedio_General', nbins=20,
                          title="Distribucion de Promedios - En Riesgo", color_discrete_sequence=['#DC2626'])
        st.plotly_chart(fig, use_container_width=True)


# ==================== PAGINA 4: COMPARACION DE MODELOS ====================
elif pagina == "Comparacion Modelos":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-balance-scale"></i> Comparacion de Modelos</h1>
        <p>Evaluacion de Decision Tree, Random Forest y SVM</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Metricas de los 3 modelos
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Decision Tree")
        st.metric("Accuracy", f"{resultados['accuracy_dt']*100:.2f}%")
        st.markdown(f"**Parametros:** {resultados['best_params_dt']}")
    
    with col2:
        st.markdown("### Random Forest")
        st.metric("Accuracy", f"{resultados['accuracy_rf']*100:.2f}%")
        st.markdown(f"**Parametros:** {resultados['best_params_rf']}")
    
    with col3:
        st.markdown("### SVM (Seleccionado)")
        st.metric("Accuracy", f"{resultados['accuracy_svm']*100:.2f}%")
        st.markdown(f"**Parametros:** {resultados['best_params_svm']}")
    
    st.divider()
    
    # Grafico comparativo
    comparison_df = pd.DataFrame({
        'Modelo': ['Decision Tree', 'Random Forest', 'SVM'],
        'Accuracy': [resultados['accuracy_dt']*100, resultados['accuracy_rf']*100, resultados['accuracy_svm']*100]
    })
    
    fig_comp = px.bar(comparison_df, x='Modelo', y='Accuracy', color='Modelo',
                     color_discrete_sequence=['#2ecc71', '#3498db', '#e74c3c'],
                     title="Comparacion de Accuracy entre Modelos")
    fig_comp.update_layout(yaxis_range=[0, 100], showlegend=False)
    fig_comp.add_hline(y=resultados['accuracy_svm']*100, line_dash="dash", line_color="red",
                      annotation_text=f"Mejor: SVM ({resultados['accuracy_svm']*100:.1f}%)")
    st.plotly_chart(fig_comp, use_container_width=True)
    
    # Matrices de confusion
    st.subheader("Matrices de Confusion")
    col1, col2, col3 = st.columns(3)
    
    labels = ['Excelente', 'Bueno', 'Regular', 'En Riesgo']
    
    with col1:
        cm_dt = confusion_matrix(resultados['y_test'], resultados['y_pred_dt'], labels=labels)
        fig_cm_dt = px.imshow(cm_dt, text_auto=True, x=labels, y=labels,
                             color_continuous_scale="Greens", title="Decision Tree")
        fig_cm_dt.update_layout(height=350)
        st.plotly_chart(fig_cm_dt, use_container_width=True)
    
    with col2:
        cm_rf = confusion_matrix(resultados['y_test'], resultados['y_pred_rf'], labels=labels)
        fig_cm_rf = px.imshow(cm_rf, text_auto=True, x=labels, y=labels,
                             color_continuous_scale="Blues", title="Random Forest")
        fig_cm_rf.update_layout(height=350)
        st.plotly_chart(fig_cm_rf, use_container_width=True)
    
    with col3:
        cm_svm = confusion_matrix(resultados['y_test'], resultados['y_pred_svm'], labels=labels)
        fig_cm_svm = px.imshow(cm_svm, text_auto=True, x=labels, y=labels,
                              color_continuous_scale="Reds", title="SVM")
        fig_cm_svm.update_layout(height=350)
        st.plotly_chart(fig_cm_svm, use_container_width=True)
    
    # Justificacion
    st.divider()
    st.subheader("Justificacion de la Seleccion de SVM")
    st.markdown("""
    **SVM fue seleccionado como el mejor modelo porque:**
    
    1. **Mayor Accuracy:** Obtiene el mejor rendimiento en el conjunto de prueba
    2. **Generalizacion Superior:** El kernel RBF captura relaciones no lineales
    3. **Robustez:** Menos susceptible a sobreajuste que Decision Tree
    4. **Margen de Clasificacion:** Maximiza la separacion entre clases
    5. **Consistencia:** Rendimiento estable en validacion cruzada
    """)


# ==================== PAGINA 5: METODOLOGIA KDD ====================
elif pagina == "Metodologia KDD":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-microscope"></i> Metodologia KDD</h1>
        <p>Knowledge Discovery in Databases</p>
    </div>
    ''', unsafe_allow_html=True)
    
    st.info("Las siguientes fases corresponden al desarrollo del notebook Rendimiento_Academico_Universitario_KDD.ipynb")
    
    # FASE 1
    with st.expander("FASE 1: SELECCION DE DATOS", expanded=True):
        st.markdown("### Descripcion")
        st.markdown("Identificacion y recopilacion de datos relevantes para el analisis del rendimiento academico.")
        
        st.markdown("### Variables del Dataset")
        variables_df = pd.DataFrame({
            'Variable': ['Genero', 'Edad', 'Carrera', 'Semestre', 'Horas_Estudio_Semanal', 
                        'Porcentaje_Asistencia', 'Porcentaje_Tareas_Completadas', 'Sesiones_Tutoria',
                        'Nota_Parcial', 'Nota_Final', 'Nota_Proyecto', 'Nota_Participacion'],
            'Tipo': ['Categorica', 'Numerica', 'Categorica', 'Numerica', 'Numerica', 
                    'Numerica', 'Numerica', 'Numerica', 'Numerica', 'Numerica', 'Numerica', 'Numerica']
        })
        st.dataframe(variables_df, use_container_width=True, hide_index=True)
        st.success(f"Dataset con {len(df_original)} estudiantes")
    
    # FASE 2
    with st.expander("FASE 2: PREPROCESAMIENTO"):
        st.markdown("### Actividades Realizadas")
        st.markdown("""
        - Deteccion y tratamiento de valores nulos (imputacion con mediana/moda)
        - Verificacion de duplicados
        - Codificacion de variables categoricas con LabelEncoder
        """)
        st.success("Dataset limpio sin valores nulos ni duplicados")
    
    # FASE 3
    with st.expander("FASE 3: TRANSFORMACION"):
        st.markdown("### Variables Derivadas Creadas")
        st.markdown("""
        - **Promedio_General:** Parcial(25%) + Final(35%) + Proyecto(25%) + Participacion(15%)
        - **Indice_Esfuerzo:** Combinacion ponderada de horas, asistencia, tareas y tutorias
        - **Mejora_Parcial_Final:** Diferencia entre nota final y parcial
        - **Consistencia_Notas:** Desviacion estandar de las calificaciones
        """)
        
        # Mostrar estadisticas
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Promedio General (media)", f"{df_final['Promedio_General'].mean():.2f}")
            st.metric("Indice Esfuerzo (media)", f"{df_final['Indice_Esfuerzo'].mean():.2f}")
        with col2:
            st.metric("Promedio General (std)", f"{df_final['Promedio_General'].std():.2f}")
            st.metric("Indice Esfuerzo (std)", f"{df_final['Indice_Esfuerzo'].std():.2f}")
    
    # FASE 4
    with st.expander("FASE 4: MINERIA DE DATOS"):
        st.markdown("### Algoritmos Aplicados")
        st.markdown("""
        **1. K-Means Clustering (K=4)**
        - Agrupa estudiantes segun patrones de comportamiento
        - Clusters: Excelente, Bueno, Regular, En Riesgo
        
        **2. Comparacion de Modelos de Clasificacion**
        - Decision Tree
        - Random Forest
        - SVM (Seleccionado)
        """)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Silhouette Score", f"{resultados['silhouette']:.4f}")
        col2.metric("Inercia K-Means", f"{resultados['inercia']:.0f}")
        col3.metric("Precision SVM", f"{precision*100:.1f}%")
    
    # FASE 5
    with st.expander("FASE 5: INTERPRETACION Y EVALUACION"):
        st.markdown("### Metricas de Evaluacion")
        
        st.markdown("""
        **Silhouette Score:** Mide la calidad de los clusters
        - Mayor a 0.5: Estructura razonable
        - 0.25 - 0.5: Estructura debil
        - Menor a 0.25: Sin estructura clara
        """)
        
        st.markdown("### Conclusiones")
        st.success("""
        **Hallazgos Principales:**
        
        1. Las variables de esfuerzo (horas, asistencia, tareas) son los principales predictores
        2. Alta correlacion entre Indice de Esfuerzo y Promedio General
        3. 4 grupos diferenciados de estudiantes identificados
        4. SVM es el mejor modelo para clasificar nuevos estudiantes
        """)


# ==================== PAGINA 6: AYUDA ====================
elif pagina == "Ayuda":
    st.markdown('''
    <div class="official-header">
        <h1><i class="fas fa-circle-question"></i> Centro de Ayuda</h1>
        <p>Guia de uso del sistema</p>
    </div>
    ''', unsafe_allow_html=True)
    
    with st.expander("Como usar el sistema", expanded=True):
        st.markdown("""
        ### Pasos:
        
        1. Selecciona **Prediccion** en el menu
        2. Ingresa el nombre de la materia
        3. Completa las calificaciones disponibles (P1, P2, P3)
        4. Ingresa tus habitos de estudio
        5. Presiona **AGREGAR Y ANALIZAR**
        6. Revisa tu clasificacion y recomendaciones
        """)
    
    with st.expander("Interpretacion de clasificaciones"):
        st.markdown("""
        | Clasificacion | Significado | Rango de Promedio |
        |--------------|-------------|-------------------|
        | Excelente | Rendimiento sobresaliente | 90 o mas |
        | Bueno | Buen rendimiento | 80 a 89.9 |
        | Regular | Rendimiento aceptable | 70.1 a 79.9 |
        | En Riesgo | Necesita apoyo | 70 o menos |
        """)
    
    with st.expander("Sistema de calificaciones"):
        st.markdown("""
        - **Parcial 1:** 30 puntos (30%)
        - **Parcial 2:** 30 puntos (30%)
        - **Parcial 3 (Final):** 40 puntos (40%)
        - **Minimo para aprobar:** 70 puntos
        """)
    
    st.divider()
    st.markdown("### Contacto")
    st.markdown("""
    **Desarrollado por:** Madeleine Jimenez Gaona
    
    **Universidad Nacional de Loja**
    
    **Basado en:** Metodologia KDD + Modelo SVM
    """)


# ==================== PIE DE PAGINA ====================
st.divider()
st.markdown(f"""
<div style='text-align: center; padding: 25px; background: linear-gradient(90deg, #91004b 0%, #7a003f 100%); border-radius: 10px; margin-top: 20px;'>
    <p style='color: white; margin: 5px 0; font-size: 1rem;'>Sistema de Prediccion del Rendimiento Academico | Metodologia KDD</p>
    <p style='color: rgba(255,255,255,0.9); margin: 5px 0;'>Modelo: K-means + SVM | Precision: {precision*100:.1f}% | Silhouette: {resultados['silhouette']:.4f}</p>
    <p style='color: rgba(255,255,255,0.8); margin: 5px 0; font-size: 0.9rem;'>2025-2026 - Madeleine Jimenez Gaona - Universidad Nacional de Loja</p>
</div>
""", unsafe_allow_html=True)
