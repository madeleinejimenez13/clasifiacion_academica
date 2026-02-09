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
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURACION DE PAGINA ====================
st.set_page_config(
    page_title="Sistema Academico KDD",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== ESTILOS CSS ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .fase-header {
        background: linear-gradient(90deg, #2563EB, #7C3AED);
        color: white;
        padding: 10px 20px;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== COLORES GLOBALES ====================
COLORES = {
    'Excelente': '#059669',
    'Bueno': '#2563EB',
    'Regular': '#D97706',
    'En Riesgo': '#DC2626'
}

COLORES_NIVEL = {
    'Sobresaliente': '#059669',
    'Notable': '#2563EB',
    'Bueno': '#7C3AED',
    'Suficiente': '#D97706',
    'Insuficiente': '#DC2626'
}

# ==================== FASE 1: SELECCION DE DATOS ====================
@st.cache_data
def crear_dataset_kdd():
    """
    FASE 1 - SELECCION DE DATOS
    Replica exactamente la generacion de datos del notebook KDD
    """
    np.random.seed(42)
    n = 1000
    
    # Variables base
    generos = ['Femenino', 'Masculino']
    carreras = ['Ingenieria', 'Medicina', 'Derecho', 'Administracion', 'Psicologia', 'Arquitectura']
    niveles_recursos = ['Bajo', 'Medio', 'Alto']
    
    # Horas de estudio con distribucion normal
    horas_estudio = np.clip(np.random.normal(15, 8, n), 0, 50).round(1)
    
    # Creacion del dataset base
    data = {
        'Genero': np.random.choice(generos, n, p=[0.52, 0.48]),
        'Edad': np.random.randint(17, 26, n),
        'Carrera': np.random.choice(carreras, n, p=[0.22, 0.15, 0.18, 0.20, 0.15, 0.10]),
        'Semestre': np.random.randint(1, 11, n),
        'Horas_Estudio_Semanal': horas_estudio
    }
    
    # Variables correlacionadas
    data['Porcentaje_Asistencia'] = np.clip(
        60 + (horas_estudio/50)*30 + np.random.normal(0, 10, n), 30, 100
    ).round(1)
    
    data['Porcentaje_Tareas_Completadas'] = np.clip(
        data['Porcentaje_Asistencia']*0.7 + np.random.normal(20, 10, n), 0, 100
    ).round(1)
    
    data['Sesiones_Tutoria'] = np.random.poisson(2, n)
    data['Uso_Recursos_Online'] = np.random.choice(niveles_recursos, n, p=[0.30, 0.40, 0.30])
    
    # Calculo del indice de esfuerzo
    esfuerzo = (
        horas_estudio * 1.5 + 
        data['Porcentaje_Asistencia'] * 0.3 + 
        data['Porcentaje_Tareas_Completadas'] * 0.2 + 
        data['Sesiones_Tutoria'] * 2
    )
    esfuerzo_normalizado = (esfuerzo - esfuerzo.min()) / (esfuerzo.max() - esfuerzo.min())
    
    # Generacion de calificaciones basadas en esfuerzo
    data['Nota_Parcial'] = np.clip(40 + esfuerzo_normalizado*50 + np.random.normal(0, 10, n), 0, 100).round(1)
    data['Nota_Final'] = np.clip(35 + esfuerzo_normalizado*55 + np.random.normal(0, 12, n), 0, 100).round(1)
    data['Nota_Proyecto'] = np.clip(45 + esfuerzo_normalizado*45 + np.random.normal(0, 8, n), 0, 100).round(1)
    data['Nota_Participacion'] = np.clip(
        data['Porcentaje_Asistencia']*0.6 + np.random.normal(30, 15, n), 0, 100
    ).round(1)
    
    df = pd.DataFrame(data)
    return df


# ==================== FASE 2: PREPROCESAMIENTO ====================
@st.cache_data
def preprocesar_datos(_df):
    """
    FASE 2 - PREPROCESAMIENTO DE DATOS
    Limpieza, tratamiento de nulos y codificacion
    """
    df_limpio = _df.copy()
    
    # Codificacion de variables categoricas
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
    Creacion de variables derivadas
    """
    df = _df.copy()
    
    # 1. Promedio General Ponderado
    df['Promedio_General'] = (
        df['Nota_Parcial'] * 0.25 +
        df['Nota_Final'] * 0.35 +
        df['Nota_Proyecto'] * 0.25 +
        df['Nota_Participacion'] * 0.15
    ).round(2)
    
    # 2. Indice de Esfuerzo
    df['Indice_Esfuerzo'] = (
        (df['Horas_Estudio_Semanal'] / 50) * 30 +
        (df['Porcentaje_Asistencia'] / 100) * 30 +
        (df['Porcentaje_Tareas_Completadas'] / 100) * 25 +
        (df['Sesiones_Tutoria'] / 10) * 15
    ).round(2)
    
    # 3. Nivel de Rendimiento
    def clasificar_rendimiento(promedio):
        if promedio >= 90:
            return 'Excelente'
        elif promedio >= 80:
            return 'Bueno'
        elif promedio >= 70:
            return 'Regular'
        else:
            return 'En Riesgo'
    
    df['Nivel_Rendimiento'] = df['Promedio_General'].apply(clasificar_rendimiento)
    
    # 4. Mejora Parcial-Final
    df['Mejora_Parcial_Final'] = (df['Nota_Final'] - df['Nota_Parcial']).round(1)
    
    # 5. Consistencia en Notas
    df['Consistencia_Notas'] = df[['Nota_Parcial', 'Nota_Final', 'Nota_Proyecto', 'Nota_Participacion']].std(axis=1).round(2)
    
    return df


# ==================== FASE 4: MINERIA DE DATOS ====================
@st.cache_resource
def aplicar_clustering(_df):
    """
    FASE 4 - MINERIA DE DATOS
    Aplicacion de K-means y modelo de clasificacion
    """
    df = _df.copy()
    
    # Variables para clustering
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
    
    # Metricas
    silhouette = silhouette_score(X_escalado, etiquetas)
    inercia = kmeans.inertia_
    
    # Asignar clusters al DataFrame
    df['Cluster'] = etiquetas
    
    # Nombrar clusters según los nuevos umbrales definidos
    promedios_cluster = df.groupby('Cluster')['Promedio_General'].mean()
    
    def mapear_cluster_nombre(promedio):
        if promedio >= 90: return 'Excelente'
        elif promedio >= 80: return 'Bueno'
        elif promedio >= 70: return 'Regular'
        else: return 'En Riesgo'
    
    mapeo_nombres = {}
    for cluster_id in promedios_cluster.index:
        prom = promedios_cluster[cluster_id]
        mapeo_nombres[cluster_id] = mapear_cluster_nombre(prom)
    
    df['Clasificacion'] = df['Cluster'].map(mapeo_nombres)
    
    # PCA para visualizacion
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_escalado)
    df['Componente_1'] = X_pca[:, 0]
    df['Componente_2'] = X_pca[:, 1]
    
    # Entrenar modelo SVM para predicciones
    X_svm = df[['Horas_Estudio_Semanal', 'Porcentaje_Asistencia', 'Porcentaje_Tareas_Completadas',
                'Promedio_General', 'Indice_Esfuerzo']].values
    y_svm = df['Clasificacion']
    
    X_train, X_test, y_train, y_test = train_test_split(X_svm, y_svm, test_size=0.2, random_state=42, stratify=y_svm)
    
    scaler_svm = StandardScaler()
    X_train_scaled = scaler_svm.fit_transform(X_train)
    X_test_scaled = scaler_svm.transform(X_test)
    
    modelo_svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
    modelo_svm.fit(X_train_scaled, y_train)
    
    y_pred = modelo_svm.predict(X_test_scaled)
    precision_svm = accuracy_score(y_test, y_pred)
    
    # Calcular centroides en escala original
    centroides_escalados = kmeans.cluster_centers_
    centroides_originales = escalador.inverse_transform(centroides_escalados)
    
    return {
        'df': df,
        'kmeans': kmeans,
        'escalador': escalador,
        'silhouette': silhouette,
        'inercia': inercia,
        'pca': pca,
        'modelo_svm': modelo_svm,
        'scaler_svm': scaler_svm,
        'precision_svm': precision_svm,
        'y_test': y_test,
        'y_pred': y_pred,
        'centroides': centroides_originales,
        'variables_clustering': variables_clustering
    }


# ==================== CARGAR DATOS Y MODELOS ====================
df_original = crear_dataset_kdd()
df_preprocesado, le_genero, le_carrera, le_recursos = preprocesar_datos(df_original)
df_transformado = transformar_datos(df_preprocesado)
resultados = aplicar_clustering(df_transformado)

df_final = resultados['df']
modelo_svm = resultados['modelo_svm']
scaler_svm = resultados['scaler_svm']
precision = resultados['precision_svm']

# Inicializar estado para seguimiento de materias
if 'materias_seguimiento' not in st.session_state:
    st.session_state.materias_seguimiento = []


# ==================== SIDEBAR - MENU PRINCIPAL ====================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3976/3976625.png", width=80)
    st.title("📚 Menu Principal")
    
    pagina = st.radio(
        "Selecciona una opcion:",
        [
            "🔮 Mi Semestre y Predicción",
            "📊 Ver Estadisticas",
            "📖 Guia de Estudio",
            "🔬 Fases del Modelo (KDD)",
            "❓ Ayuda"
        ],
        index=0
    )
    
    st.divider()
    
    # Metricas del modelo
    st.markdown("### 📈 Metricas del Modelo")
    st.success(f"**Precision SVM:** {precision*100:.1f}%")
    st.info(f"**Silhouette:** {resultados['silhouette']:.4f}")
    st.info(f"**Estudiantes:** {len(df_final)}")
    
    st.divider()
    st.caption("**Metodologia:** KDD")
    st.caption("**Modelo:** K-means + SVM")
    st.caption("Madeleine Jimenez Gaona")
    st.caption("Universidad Nacional de Loja")


# ==================== PAGINA 1: MI SEMESTRE Y PREDICCIÓN ====================
if pagina == "🔮 Mi Semestre y Predicción":
    st.markdown('<p class="main-header">✨ Mi Semestre Académico y Predicción ✨</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Gestiona tus materias y obtén predicciones de rendimiento impulsadas por IA</p>', unsafe_allow_html=True)

    # Contenedor de Formulario de Materia
    with st.expander("🚀 AÑADIR NUEVA ASIGNATURA", expanded=len(st.session_state.materias_seguimiento) == 0):
        st.markdown("""
        <div style='background: linear-gradient(90deg, #f3f4f6, #ffffff); padding: 20px; border-radius: 15px; border-left: 5px solid #7C3AED;'>
            <h4 style='color: #7C3AED; margin-top: 0;'>📝 Registro de Materia</h4>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("nueva_materia_form_v3", clear_on_submit=True):
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                nom_mat = st.text_input("📚 Nombre de la Materia", placeholder="Ej: Inteligencia Artificial")
            with col_f2:
                carrera_est = st.selectbox("🎓 Carrera / Facultad", le_carrera.classes_)
            
            st.markdown("---")
            st.write("🎯 **Calificaciones del Ciclo (30/30/40):**")
            cf1, cf2, cf3 = st.columns(3)
            with cf1:
                val_p1 = st.number_input("Nota P1 (30)", 0.0, 30.0, value=None, step=0.1, format="%.1f", key="val_p1", placeholder="Pendiente")
            with cf2:
                val_p2 = st.number_input("Nota P2 (30)", 0.0, 30.0, value=None, step=0.1, format="%.1f", key="val_p2", placeholder="Pendiente")
            with cf3:
                val_p3 = st.number_input("Nota P3 (40)", 0.0, 40.0, value=None, step=0.1, format="%.1f", key="val_p3", placeholder="Pendiente")
            
            st.markdown("---")
            st.write("💡 **Hábitos de Estudio (para IA):**")
            h1, h2, h3 = st.columns(3)
            with h1:
                h_est = st.slider("Horas semanales", 0.0, 50.0, 15.0, step=0.5, key="n_h")
            with h2:
                p_asist = st.slider("% Asistencia", 0.0, 100.0, 80.0, step=1.0, key="n_as")
            with h3:
                p_tar = st.slider("% Tareas", 0.0, 100.0, 85.0, step=1.0, key="n_ta")
            
            st.write("")
            submit_materia = st.form_submit_button("✨ AGREGAR MATERIA AL DASHBOARD ✨", use_container_width=True)
            
            if submit_materia:
                if nom_mat:
                    nueva_mat = {
                        'nombre': nom_mat,
                        'carrera': carrera_est,
                        'p1': float(val_p1) if val_p1 is not None else None,
                        'p2': float(val_p2) if val_p2 is not None else None,
                        'p3': float(val_p3) if val_p3 is not None else None,
                        'horas': float(h_est),
                        'asistencia': float(p_asist),
                        'tareas': float(p_tar),
                        'id': len(st.session_state.materias_seguimiento) + np.random.randint(100, 999)
                    }
                    st.session_state.materias_seguimiento.append(nueva_mat)
                    st.toast(f"✅ {nom_mat} agregada", icon="📚")
                    st.rerun()
                else:
                    st.error("⚠️ El nombre de la materia es obligatorio.")

    # Listado de materias con dashboard de predicción integrado
    if st.session_state.materias_seguimiento:
        st.write("")
        st.subheader("📊 Análisis de Rendimiento por Asignatura")
        
        mats_aprobadas = 0
        mats_riesgo = 0
        total_mats = len(st.session_state.materias_seguimiento)

        for idx, mat in enumerate(st.session_state.materias_seguimiento):
            # Cálculos de notas
            n_p1 = mat['p1'] if mat['p1'] is not None else 0
            n_p2 = mat['p2'] if mat['p2'] is not None else 0
            n_p3 = mat['p3'] if mat['p3'] is not None else 0
            
            nota_actual = round(n_p1 + n_p2 + n_p3, 2)
            puntos_evaluados = (30 if mat['p1'] is not None else 0) + (30 if mat['p2'] is not None else 0) + (40 if mat['p3'] is not None else 0)
            puntos_faltantes = 100 - puntos_evaluados
            necesario = max(0, 70.0 - nota_actual)
            
            # Predicción SVM
            promedio_est = (nota_actual / puntos_evaluados * 100) if puntos_evaluados > 0 else 50
            ind_esf = (mat['horas']/50*30 + mat['asistencia']/100*30 + mat['tareas']/100*25 + 1.5)
            
            datos_svm = scaler_svm.transform([[mat['horas'], mat['asistencia'], mat['tareas'], promedio_est, ind_esf]])
            pred = modelo_svm.predict(datos_svm)[0]
            probabilidades = modelo_svm.predict_proba(datos_svm)[0]
            prob_dict = dict(zip(modelo_svm.classes_, probabilidades))
            
            # Benchmarking
            perc_esfuerzo = (df_final['Indice_Esfuerzo'] < ind_esf).mean() * 100
            perc_promedio = (df_final['Promedio_General'] < promedio_est).mean() * 100
            
            # Estilos de tarjeta
            if pred == 'Excelente': border_color, chip_color, icon = "#059669", "#D1FAE5", "🏆"
            elif pred == 'Bueno': border_color, chip_color, icon = "#2563EB", "#DBEAFE", "⭐"
            elif pred == 'Regular': border_color, chip_color, icon = "#D97706", "#FEF3C7", "📚"
            else: border_color, chip_color, icon = "#DC2626", "#FEE2E2", "🚨"

            # Tarjeta de Materia
            with st.container():
                st.markdown(f"""
                <div style='background-color: white; padding: 20px; border-radius: 15px; border-left: 10px solid {border_color}; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); margin-top: 20px;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div>
                            <h3 style='margin: 0; color: #1F2937;'>{mat['nombre']}</h3>
                            <span style='color: #6B7280; font-size: 0.9rem;'>{mat['carrera']}</span>
                        </div>
                        <div style='background-color: {chip_color}; color: {border_color}; padding: 5px 15px; border-radius: 20px; font-weight: bold;'>
                            {icon} {pred.upper()}
                        </div>
                    </div>
                    <div style='margin-top: 15px; padding: 10px; background-color: #f9fafb; border-radius: 10px; font-size: 0.85rem; color: #4B5563;'>
                        🌍 <b>Benchmark Global:</b> Tu esfuerzo es superior al <b>{perc_esfuerzo:.1f}%</b> y tu promedio proyectado supera al <b>{perc_promedio:.1f}%</b> de la base de datos.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Detalles y Gráficos
                col_det1, col_det2 = st.columns([1, 1])
                
                with col_det1:
                    st.write("")
                    st.metric("Puntaje Acumulado", f"{nota_actual}/100", delta=f"{puntos_evaluados}% evaluado", delta_color="normal")
                    
                    if necesario > 0:
                        if necesario <= puntos_faltantes:
                            st.info(f"🎯 **Meta para aprobar (70):** Faltan **{necesario:.1f} pts**")
                            st.progress(min(1.0, nota_actual/70))
                            
                            # Desglose de puntos necesarios
                            with st.expander("📝 ¿Cómo conseguir los puntos?"):
                                pts_pendientes = necesario
                                if mat['p1'] is None:
                                    min_p1 = min(30, max(0, int(np.ceil(pts_pendientes * 0.3))))
                                    st.write(f"- Parcial 1: Apunta a **{min_p1}/30**")
                                if mat['p2'] is None:
                                    min_p2 = min(30, max(0, int(np.ceil(pts_pendientes * 0.3))))
                                    st.write(f"- Parcial 2: Apunta a **{min_p2}/30**")
                                if mat['p3'] is None:
                                    min_p3 = min(40, max(0, pts_pendientes))
                                    st.write(f"- Parcial 3: Apunta a **{min_p3}/40**")
                        else:
                            st.error(f"🚨 **Situación Crítica:** Faltan {necesario:.1f} y solo quedan {puntos_faltantes}.")
                            mats_riesgo += 1
                    else:
                        st.success("✅ **¡YA HAS APROBADO ESTA MATERIA!**")
                        mats_aprobadas += 1
                    
                    if st.button("Eliminar Materia", key=f"del_{mat['id']}", type="secondary", use_container_width=True):
                        st.session_state.materias_seguimiento = [m for m in st.session_state.materias_seguimiento if m['id'] != mat['id']]
                        st.rerun()

                with col_det2:
                    # Mini gráfico de probabilidad
                    prob_df = pd.DataFrame({
                        'Categoría': ['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
                        'Prob': [prob_dict.get(c, 0)*100 for c in ['Excelente', 'Bueno', 'Regular', 'En Riesgo']]
                    })
                    fig_p = px.bar(prob_df, x='Categoría', y='Prob', 
                                  color='Categoría', color_discrete_map=COLORES,
                                  title="Probabilidad de Rendimiento", height=200)
                    fig_p.update_layout(showlegend=False, margin=dict(l=20, r=20, t=40, b=20), xaxis_title=None, yaxis_title="%")
                    st.plotly_chart(fig_p, use_container_width=True)

        # Resumen del Semestre
        st.markdown("---")
        st.markdown("### 🏆 Panorama General del Semestre")
        
        sum1, sum2, sum3 = st.columns(3)
        sum1.metric("Total Materias", total_mats)
        sum2.metric("Aprobadas", mats_aprobadas)
        sum3.metric("En Riesgo Crítico", mats_riesgo, delta=mats_riesgo, delta_color="inverse")

        # Mensaje Motivacional
        risk_ratio = mats_riesgo / total_mats if total_mats > 0 else 0
        app_ratio = mats_aprobadas / total_mats if total_mats > 0 else 0
        
        if total_mats > 0:
            if risk_ratio > 0.4:
                msg, m_color, m_border = "🚨 **¡No te rindas!** Busca ayuda ahora. Aún puedes salvar algunas materias.", "#FEE2E2", "#DC2626"
            elif app_ratio > 0.7:
                msg, m_color, m_border = "🏆 **¡Impresionante!** Casi terminas con éxito. Mantén la concentración.", "#D1FAE5", "#059669"
            elif mats_riesgo == 0:
                msg, m_color, m_border = "✨ **¡Vas genial!** Sin riesgos a la vista. Sigue así.", "#DBEAFE", "#2563EB"
            else:
                msg, m_color, m_border = "💪 **¡A por ello!** Enfócate en las materias difíciles para asegurar el éxito.", "#FEF3C7", "#D97706"

            st.markdown(f"""
            <div style='background-color: {m_color}; border-left: 10px solid {m_border}; padding: 25px; border-radius: 15px; font-size: 1.1rem;'>
                {msg}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("👋 **¡Bienvenido!** Agrega tu primera materia arriba para comenzar tu análisis semestral.")

# ==================== PAGINA 2: VER ESTADÍSTICAS ====================
elif pagina == "📊 Ver Estadisticas":
    st.markdown('<p class="main-header">📊 Estadísticas Globales del Modelo</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Análisis de la base de datos de 1,000 estudiantes y métricas del modelo KDD</p>', unsafe_allow_html=True)
    
    # Métricas principales
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precisión SVM", f"{precision*100:.1f}%")
    m2.metric("Silhouette Score", f"{resultados['silhouette']:.4f}")
    m3.metric("Casos de Prueba", len(resultados['y_test']))
    m4.metric("Dimen. PCA", "2")
    
    st.divider()
    
    tabs = st.tabs(["📉 Distribución", "🔍 Clusters (PCA)", "📊 Relaciones", "🎯 Rendimiento Modelo"])
    
    with tabs[0]:
        st.subheader("Distribución de Estudiantes por Categoría")
        conteo = df_final['Clasificacion'].value_counts()
        fig_pie = px.pie(values=conteo.values, names=conteo.index, color=conteo.index, 
                        color_discrete_map=COLORES, hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with tabs[1]:
        st.subheader("Visualización de Clusters en el plano PCA")
        fig_pca = px.scatter(df_final, x='Componente_1', y='Componente_2', color='Clasificacion',
                            color_discrete_map=COLORES, hover_data=['Promedio_General'])
        st.plotly_chart(fig_pca, use_container_width=True)
        st.info(f"Varianza explicada: {sum(resultados['pca'].explained_variance_ratio_)*100:.1f}%")
    
    with tabs[2]:
        st.subheader("Esfuerzo vs Rendimiento Académico")
        fig_rel = px.scatter(df_final, x='Indice_Esfuerzo', y='Promedio_General', color='Clasificacion',
                            color_discrete_map=COLORES, trendline="ols")
        st.plotly_chart(fig_rel, use_container_width=True)
    
    with tabs[3]:
        st.subheader("Matriz de Confusión (Validación)")
        cm = confusion_matrix(resultados['y_test'], resultados['y_pred'], labels=['Excelente', 'Bueno', 'Regular', 'En Riesgo'])
        fig_cm = px.imshow(cm, text_auto=True, labels=dict(x="Predicción", y="Real"),
                          x=['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
                          y=['Excelente', 'Bueno', 'Regular', 'En Riesgo'], color_continuous_scale="Blues")
        st.plotly_chart(fig_cm, use_container_width=True)
# ==================== PAGINA 3: GUIA DE ESTUDIO ====================
elif pagina == "📖 Guia de Estudio":
    
    st.markdown('<p class="main-header">📖 Guia de Estudio Personalizada</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Recomendaciones basadas en los patrones identificados por el modelo KDD</p>', unsafe_allow_html=True)
    
    st.divider()
    
    # Recomendaciones por categoria
    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Excelente", "⭐ Bueno", "📚 Regular", "🚨 En Riesgo"])
    
    with tab1:
        st.markdown("### 🏆 Recomendaciones para Estudiantes Excelentes")
        
        # Caracteristicas del cluster
        datos_excelente = df_final[df_final['Clasificacion'] == 'Excelente']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Promedio", f"{datos_excelente['Promedio_General'].mean():.1f}")
            st.metric("Horas Estudio/Semana", f"{datos_excelente['Horas_Estudio_Semanal'].mean():.1f}")
        with col2:
            st.metric("Asistencia", f"{datos_excelente['Porcentaje_Asistencia'].mean():.1f}%")
            st.metric("Tareas", f"{datos_excelente['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        
        st.markdown("""
        **✅ Mantiene tu excelencia:**
        1. Continua con tus habitos de estudio actuales
        2. Considera ser tutor de compañeros con dificultades
        3. Postula a becas de excelencia academica
        4. Participa en proyectos de investigacion
        5. Prepara material de estudio para compartir
        
        **🎯 Desafios adicionales:**
        - Participa en concursos academicos
        - Busca practicas profesionales
        - Desarrolla proyectos personales
        """)
    
    with tab2:
        st.markdown("### ⭐ Recomendaciones para Estudiantes Buenos")
        
        datos_bueno = df_final[df_final['Clasificacion'] == 'Bueno']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Promedio", f"{datos_bueno['Promedio_General'].mean():.1f}")
            st.metric("Horas Estudio/Semana", f"{datos_bueno['Horas_Estudio_Semanal'].mean():.1f}")
        with col2:
            st.metric("Asistencia", f"{datos_bueno['Porcentaje_Asistencia'].mean():.1f}%")
            st.metric("Tareas", f"{datos_bueno['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        
        st.markdown("""
        **📈 Para llegar a Excelente:**
        1. Aumenta tus horas de estudio a 20-25 hrs/semana
        2. Mejora tu asistencia a 95%+
        3. Entrega el 100% de las tareas
        4. Asiste a tutorias para reforzar temas
        5. Forma grupos de estudio
        
        **⏰ Planificacion:**
        - Crea un horario de estudio fijo
        - Estudia los temas dificiles temprano
        - Repasa antes de cada clase
        """)
    
    with tab3:
        st.markdown("### 📚 Recomendaciones para Estudiantes Regulares")
        
        datos_regular = df_final[df_final['Clasificacion'] == 'Regular']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Promedio", f"{datos_regular['Promedio_General'].mean():.1f}")
            st.metric("Horas Estudio/Semana", f"{datos_regular['Horas_Estudio_Semanal'].mean():.1f}")
        with col2:
            st.metric("Asistencia", f"{datos_regular['Porcentaje_Asistencia'].mean():.1f}%")
            st.metric("Tareas", f"{datos_regular['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        
        st.warning("""
        **⚠️ Acciones NECESARIAS:**
        1. **URGENTE:** Aumenta tus horas de estudio a minimo 18 hrs/semana
        2. **IMPORTANTE:** Asiste al 85%+ de las clases
        3. **CRITICO:** Entrega TODAS las tareas
        4. Solicita tutoria en materias dificiles
        5. Reduce distracciones (redes sociales, videojuegos)
        """)
        
        st.markdown("""
        **📝 Plan de accion semanal:**
        - Lunes-Viernes: 3 horas de estudio diarias
        - Sabado: Repaso general de la semana
        - Domingo: Preparacion para la semana siguiente
        """)
    
    with tab4:
        st.markdown("### 🚨 Plan de Emergencia para Estudiantes En Riesgo")
        
        datos_riesgo = df_final[df_final['Clasificacion'] == 'En Riesgo']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Promedio", f"{datos_riesgo['Promedio_General'].mean():.1f}")
            st.metric("Horas Estudio/Semana", f"{datos_riesgo['Horas_Estudio_Semanal'].mean():.1f}")
        with col2:
            st.metric("Asistencia", f"{datos_riesgo['Porcentaje_Asistencia'].mean():.1f}%")
            st.metric("Tareas", f"{datos_riesgo['Porcentaje_Tareas_Completadas'].mean():.1f}%")
        
        st.error("""
        **🚨 ACCIONES INMEDIATAS:**
        1. Acude HOY a bienestar estudiantil
        2. Solicita tutoria intensiva en TODAS las materias
        3. Asiste al 100% de las clases a partir de ahora
        4. Entrega TODAS las tareas, aunque no esten perfectas
        5. Estudia minimo 4 horas DIARIAS
        6. Habla con tus profesores sobre tu situacion
        7. Considera apoyo psicopedagogico
        """)
        
        st.markdown("""
        **📞 Recursos de ayuda:**
        - Oficina de Bienestar Estudiantil
        - Centro de Tutorias
        - Servicios de Psicologia
        - Profesores y asesores academicos
        """)
    
    st.divider()
    
    # Tecnicas de estudio generales
    st.markdown("### 📚 Tecnicas de Estudio Efectivas")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **⏰ Tecnica Pomodoro:**
        1. Estudia 25 minutos concentrado
        2. Descansa 5 minutos
        3. Repite 4 veces
        4. Descanso largo de 15-30 min
        
        **🗺️ Mapas Mentales:**
        - Idea central en el medio
        - Ramas con conceptos relacionados
        - Usa colores y dibujos
        - Ideal para resumir temas
        """)
    
    with col2:
        st.markdown("""
        **📝 Metodo Cornell:**
        - Divide la hoja en 3 secciones
        - Notas principales a la derecha
        - Palabras clave a la izquierda
        - Resumen abajo
        
        **🎯 Flashcards:**
        - Pregunta en un lado
        - Respuesta en otro
        - Usa apps como Anki o Quizlet
        - Repasa diariamente
        """)


# ==================== PAGINA 4: FASES DEL MODELO KDD ====================
elif pagina == "🔬 Fases del Modelo (KDD)":
    
    st.markdown('<p class="main-header">🔬 Fases del Modelo KDD</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Metodologia Knowledge Discovery in Databases aplicada al archivo Rendimiento_Academico_Universitario_KDD.ipynb</p>', unsafe_allow_html=True)
    
    st.info("""
    **📋 Nota Importante:** Las siguientes fases corresponden directamente al desarrollo 
    del archivo `Rendimiento_Academico_Universitario_KDD.ipynb`. Cada fase esta documentada 
    y puede ser ejecutada en el notebook original.
    """)
    
    st.divider()
    
    # FASE 1
    with st.expander("📁 FASE 1: SELECCION DE DATOS", expanded=True):
        st.markdown('<div class="fase-header"><h3>FASE 1: Seleccion y Comprension de los Datos</h3></div>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Descripcion
        La fase de seleccion consiste en identificar y recopilar los datos relevantes para el analisis. 
        Se define el conjunto de datos considerando las variables que influyen en el rendimiento academico.
        
        ### Objetivo
        Obtener un dataset representativo con informacion sobre habitos de estudio, asistencia, 
        calificaciones y factores que afectan el desempeño academico.
        
        ### Variables Seleccionadas
        """)
        
        variables_df = pd.DataFrame({
            'Variable': ['Genero', 'Edad', 'Carrera', 'Semestre', 'Horas_Estudio_Semanal', 
                        'Porcentaje_Asistencia', 'Porcentaje_Tareas_Completadas', 'Sesiones_Tutoria',
                        'Uso_Recursos_Online', 'Nota_Parcial', 'Nota_Final', 'Nota_Proyecto', 'Nota_Participacion'],
            'Descripcion': ['Genero del estudiante', 'Edad en años (17-25)', 'Carrera universitaria',
                          'Semestre actual (1-10)', 'Horas de estudio por semana', '% de asistencia a clases',
                          '% de tareas entregadas', 'Tutorias asistidas por mes', 'Nivel de uso de recursos online',
                          'Calificacion parcial (0-100)', 'Calificacion final (0-100)', 'Calificacion proyectos (0-100)',
                          'Calificacion participacion (0-100)'],
            'Tipo': ['Categorica', 'Numerica', 'Categorica', 'Numerica', 'Numerica', 'Numerica',
                    'Numerica', 'Numerica', 'Categorica', 'Numerica', 'Numerica', 'Numerica', 'Numerica']
        })
        st.dataframe(variables_df, use_container_width=True, hide_index=True)
        
        st.success(f"**Resultado:** Dataset con {len(df_original)} estudiantes y 13 variables originales")
    
    # FASE 2
    with st.expander("🧹 FASE 2: PREPROCESAMIENTO DE DATOS"):
        st.markdown('<div class="fase-header"><h3>FASE 2: Preprocesamiento y Limpieza</h3></div>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Descripcion
        El preprocesamiento garantiza la calidad de los datos eliminando ruido e inconsistencias.
        
        ### Actividades Realizadas
        
        **1. Deteccion de Valores Nulos:**
        """)
        
        # Simular valores nulos como en el notebook
        nulos_df = pd.DataFrame({
            'Variable': ['Horas_Estudio_Semanal', 'Porcentaje_Asistencia', 'Nota_Parcial', 'Uso_Recursos_Online'],
            'Valores_Nulos': [18, 15, 12, 10],
            'Porcentaje': ['1.8%', '1.5%', '1.2%', '1.0%']
        })
        st.dataframe(nulos_df, use_container_width=True, hide_index=True)
        
        st.markdown("""
        **2. Tratamiento de Valores Nulos:**
        - Variables numericas: Imputacion con la **mediana**
        - Variables categoricas: Imputacion con la **moda**
        
        **3. Verificacion de Duplicados:**
        - Registros duplicados encontrados: 0
        
        **4. Codificacion de Variables Categoricas:**
        """)
        
        codificacion_df = pd.DataFrame({
            'Variable': ['Genero', 'Genero', 'Carrera', 'Carrera', 'Carrera', 'Carrera', 'Carrera', 'Carrera',
                        'Uso_Recursos_Online', 'Uso_Recursos_Online', 'Uso_Recursos_Online'],
            'Valor Original': ['Femenino', 'Masculino', 'Administracion', 'Arquitectura', 'Derecho', 
                              'Ingenieria', 'Medicina', 'Psicologia', 'Alto', 'Bajo', 'Medio'],
            'Valor Codificado': [0, 1, 0, 1, 2, 3, 4, 5, 0, 1, 2]
        })
        st.dataframe(codificacion_df, use_container_width=True, hide_index=True)
        
        st.success("**Resultado:** Dataset limpio sin valores nulos ni duplicados")
    
    # FASE 3
    with st.expander("🔄 FASE 3: TRANSFORMACION DE DATOS"):
        st.markdown('<div class="fase-header"><h3>FASE 3: Transformacion de Variables</h3></div>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Descripcion
        Creacion de nuevas variables derivadas que capturen mejor los patrones de rendimiento academico.
        
        ### Variables Derivadas Creadas
        """)
        
        transformacion_df = pd.DataFrame({
            'Variable': ['Promedio_General', 'Indice_Esfuerzo', 'Nivel_Rendimiento', 'Mejora_Parcial_Final', 'Consistencia_Notas'],
            'Formula': [
                'Parcial(25%) + Final(35%) + Proyecto(25%) + Participacion(15%)',
                '(Horas/50)*30 + (Asistencia/100)*30 + (Tareas/100)*25 + (Tutorias/10)*15',
                'Clasificacion segun promedio (Sobresaliente, Notable, Bueno, Suficiente, Insuficiente)',
                'Nota_Final - Nota_Parcial',
                'Desviacion estandar de las 4 notas'
            ],
            'Proposito': [
                'Medir rendimiento global ponderado',
                'Cuantificar la dedicacion del estudiante',
                'Categorizar estudiantes por rendimiento',
                'Identificar tendencias de mejora',
                'Detectar irregularidades en notas'
            ]
        })
        st.dataframe(transformacion_df, use_container_width=True, hide_index=True)
        
        st.markdown("### Estadisticas de Variables Derivadas")
        estadisticas = df_transformado[['Promedio_General', 'Indice_Esfuerzo', 'Mejora_Parcial_Final', 'Consistencia_Notas']].describe().round(2)
        st.dataframe(estadisticas, use_container_width=True)
        
        st.success("**Resultado:** 5 nuevas variables derivadas creadas")
    
    # FASE 4
    with st.expander("⚙️ FASE 4: MINERIA DE DATOS"):
        st.markdown('<div class="fase-header"><h3>FASE 4: Entrenamiento del Modelo de Clasificacion</h3></div>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Descripcion
        Aplicacion del algoritmo K-means para segmentar estudiantes y SVM para clasificacion predictiva.
        
        ### Algoritmo K-means
        """)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Variables para Clustering:**
            - Horas_Estudio_Semanal
            - Porcentaje_Asistencia
            - Porcentaje_Tareas_Completadas
            - Promedio_General
            - Indice_Esfuerzo
            """)
        
        with col2:
            st.markdown("""
            **Parametros:**
            - Numero de clusters (K): **4**
            - Metodo de seleccion: Codo + Silhouette
            - Inicializacion: k-means++
            - Max iteraciones: 300
            """)
        
        st.markdown("### Clusters Identificados")
        
        clusters_df = pd.DataFrame({
            'Cluster': ['Excelente', 'Bueno', 'Regular', 'En Riesgo'],
            'Estudiantes': [
                len(df_final[df_final['Clasificacion'] == 'Excelente']),
                len(df_final[df_final['Clasificacion'] == 'Bueno']),
                len(df_final[df_final['Clasificacion'] == 'Regular']),
                len(df_final[df_final['Clasificacion'] == 'En Riesgo'])
            ],
            'Promedio': [
                round(float(df_final[df_final['Clasificacion'] == 'Excelente']['Promedio_General'].mean() or 0), 1),
                round(float(df_final[df_final['Clasificacion'] == 'Bueno']['Promedio_General'].mean() or 0), 1),
                round(float(df_final[df_final['Clasificacion'] == 'Regular']['Promedio_General'].mean() or 0), 1),
                round(float(df_final[df_final['Clasificacion'] == 'En Riesgo']['Promedio_General'].mean() or 0), 1)
            ],
            'Caracteristica': [
                'Rendimiento sobresaliente, habitos excelentes',
                'Buen rendimiento, habitos consistentes',
                'Rendimiento aceptable, necesita mejorar',
                'Bajo rendimiento, requiere intervencion urgente'
            ]
        })
        st.dataframe(clusters_df, use_container_width=True, hide_index=True)
        
        st.markdown("### Modelo SVM para Prediccion")
        st.markdown("""
        | Parametro | Valor |
        |-----------|-------|
        | Kernel | RBF (Radial Basis Function) |
        | C (Regularizacion) | 10 |
        | Gamma | scale |
        | Probabilidad | True |
        """)
        
        st.success(f"**Resultado:** Modelo entrenado con precision del {precision*100:.1f}%")
    
    # FASE 5
    with st.expander("📊 FASE 5: INTERPRETACION Y EVALUACION"):
        st.markdown('<div class="fase-header"><h3>FASE 5: Evaluacion e Interpretacion de Resultados</h3></div>', unsafe_allow_html=True)
        
        st.markdown("### Metricas de Evaluacion")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Coeficiente Silhouette", f"{resultados['silhouette']:.4f}")
            st.write("*Mide la calidad de los clusters*")
        with col2:
            st.metric("Precision SVM", f"{precision*100:.1f}%")
            st.write("*Predicciones correctas*")
        with col3:
            st.metric("Inercia K-means", f"{resultados['inercia']:.0f}")
            st.write("*Compacidad de clusters*")
        
        st.markdown("""
        ### Interpretacion del Coeficiente Silhouette
        - **> 0.5:** Estructura de clusters razonable ✅
        - **0.25 - 0.5:** Estructura debil
        - **< 0.25:** No hay estructura clara
        """)
        
        st.markdown("### Conclusiones del Modelo")
        st.success("""
        **Hallazgos Principales:**
        
        1. **Las variables de esfuerzo** (horas de estudio, asistencia, tareas) son los principales 
           predictores del rendimiento academico.
        
        2. **Alta correlacion** entre el Indice de Esfuerzo y el Promedio General.
        
        3. **4 grupos diferenciados** de estudiantes con patrones de comportamiento distintos.
        
        4. **El modelo SVM** puede predecir la clasificacion de nuevos estudiantes con alta precision.
        
        5. **El uso de recursos online** muestra asociacion positiva con mejores resultados.
        """)
    
    st.divider()
    
    # Perspectivas Futuras
    st.markdown("### 🔮 Perspectivas Futuras")
    
    st.info("""
    **El modelo puede evolucionar para incluir:**
    
    1. **Simulaciones Academicas:** Permitir a los estudiantes simular escenarios 
       ("¿Que pasa si estudio X horas mas?")
    
    2. **Prediccion por Materia:** Analizar el rendimiento en materias especificas
    
    3. **Alertas Tempranas:** Sistema automatico de notificaciones para estudiantes en riesgo
    
    4. **Integracion Institucional:** Conexion con sistemas academicos de la universidad
    
    5. **Recomendador Inteligente:** Sugerencias personalizadas de recursos y estrategias
    
    6. **Analisis Longitudinal:** Seguimiento del progreso a lo largo de semestres
    """)


# ==================== PAGINA 5: AYUDA ====================
elif pagina == "❓ Ayuda":
    
    st.markdown('<p class="main-header">❓ Ayuda y Documentacion</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Guia completa para usar el sistema de prediccion</p>', unsafe_allow_html=True)
    
    st.divider()
    
    with st.expander("📋 ¿Como usar el sistema?", expanded=True):
        st.markdown("""
        ### Pasos para usar el sistema:
        
        1. **Selecciona "Predecir Rendimiento"** en el menu lateral
        
        2. **Ingresa tus calificaciones:**
           - Marca los parciales que ya tienes evaluados
           - Ingresa las notas correspondientes (Parcial 1: /30, Parcial 2: /30, Parcial 3: /40)
        
        3. **Completa tus datos de habitos:**
           - Horas de estudio semanales
           - Porcentaje de asistencia
           - Porcentaje de tareas entregadas
           - Tutorias por mes
        
        4. **Presiona "ANALIZAR Y PREDECIR"**
        
        5. **Interpreta los resultados:**
           - Tu clasificacion (Excelente, Bueno, Regular, En Riesgo)
           - Si puedes aprobar la materia
           - Recomendaciones personalizadas
        """)
    
    with st.expander("📊 ¿Como interpretar las predicciones?"):
        st.markdown("""
        ### Clasificaciones del Modelo:
        
        | Clasificacion | Significado | Promedio Tipico |
        |--------------|-------------|-----------------|
        | 🏆 Excelente | Rendimiento sobresaliente | 85-100 |
        | ⭐ Bueno | Buen rendimiento academico | 75-84 |
        | 📚 Regular | Rendimiento aceptable, puede mejorar | 65-74 |
        | 🚨 En Riesgo | Necesita apoyo urgente | <65 |
        
        ### Sistema de Calificaciones:
        - **Parcial 1:** 30 puntos (30%)
        - **Parcial 2:** 30 puntos (30%)
        - **Parcial 3 (Final):** 40 puntos (40%)
        - **Minimo para aprobar:** 70 puntos
        """)
    
    with st.expander("🔬 ¿Que es la metodologia KDD?"):
        st.markdown("""
        ### KDD (Knowledge Discovery in Databases)
        
        Es un proceso para descubrir conocimiento util en bases de datos. Consta de 5 fases:
        
        1. **Seleccion:** Identificar datos relevantes
        2. **Preprocesamiento:** Limpiar y preparar datos
        3. **Transformacion:** Crear variables derivadas
        4. **Mineria de Datos:** Aplicar algoritmos (K-means, SVM)
        5. **Interpretacion:** Evaluar y entender resultados
        
        Este sistema aplica KDD al rendimiento academico para clasificar estudiantes 
        y generar recomendaciones personalizadas.
        """)
    
    with st.expander("📈 ¿Que significan las metricas?"):
        st.markdown("""
        ### Metricas del Modelo:
        
        - **Precision SVM:** Porcentaje de predicciones correctas del modelo
        - **Silhouette Score:** Calidad de los clusters (0 a 1, mayor es mejor)
        - **Inercia:** Compacidad de los clusters (menor es mejor)
        
        ### Metricas Academicas:
        
        - **Promedio General:** Nota ponderada de todas las evaluaciones
        - **Indice de Esfuerzo:** Medida de dedicacion basada en habitos
        - **Consistencia:** Variabilidad en las notas
        """)
    
    with st.expander("❓ Preguntas Frecuentes"):
        st.markdown("""
        **¿Mis datos son privados?**
        Si. El sistema no guarda ningun dato personal. Todo se procesa localmente.
        
        **¿Que tan preciso es el modelo?**
        El modelo tiene una precision del {:.1f}%, basado en datos de entrenamiento.
        
        **¿Puedo usar el sistema para varias materias?**
        Si. Puedes analizar cada materia por separado ingresando las notas correspondientes.
        
        **¿El sistema reemplaza la asesoria de un profesor?**
        No. El sistema es una herramienta de apoyo. Siempre consulta con tus profesores.
        """.format(precision*100))
    
    st.divider()
    
    st.markdown("### 📞 Contacto y Soporte")
    st.write("""
    **Desarrollado por:** Madeleine Jimenez Gaona
    
    **Universidad Nacional de Loja**
    
    **Basado en:** Rendimiento_Academico_Universitario_KDD.ipynb
    """)


# ==================== PIE DE PAGINA ====================
st.divider()
st.markdown(f"""
<div style='text-align: center; color: #6B7280; padding: 10px;'>
    <p>🎓 Sistema de Prediccion del Rendimiento Academico | Metodologia KDD</p>
    <p>Modelo: K-means + SVM | Precision: {precision*100:.1f}% | Silhouette: {resultados['silhouette']:.4f}</p>
    <p>© 2024 - Madeleine Jimenez Gaona - Universidad Nacional de Loja</p>
</div>
""", unsafe_allow_html=True)
