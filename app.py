
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import time
from pathlib import Path

# -----------------------------------------
# CONFIGURACIÓN DE LA APLICACIÓN
# -----------------------------------------

st.set_page_config(
    page_title="Detección de defectos industriales",
    page_icon="🔍",
    layout="wide"
)

RUTA_MODELO = Path("modelos/yolo11n_neu_det_best.pt")

CLASES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

# -----------------------------------------
# CARGA DEL MODELO
# -----------------------------------------

@st.cache_resource
def cargar_modelo():
    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {RUTA_MODELO}"
        )
    return YOLO(str(RUTA_MODELO))


st.title("Sistema de detección de defectos industriales")
st.caption("Modelo YOLO11n entrenado con el conjunto de datos NEU-DET")

st.markdown("""
Esta aplicación permite identificar defectos superficiales
en imágenes de acero mediante un modelo de detección de objetos.
""")

try:
    modelo = cargar_modelo()
    st.success("Modelo YOLO11n cargado correctamente.")
except Exception as error:
    st.error(f"No fue posible cargar el modelo: {error}")
    st.stop()

# -----------------------------------------
# PARÁMETROS
# -----------------------------------------

st.sidebar.header("Parámetros de detección")

confianza = st.sidebar.slider(
    "Umbral de confianza",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

st.sidebar.info(
    "El umbral determina la confianza mínima "
    "para mostrar una detección."
)

# -----------------------------------------
# CARGA DE IMAGEN
# -----------------------------------------

st.subheader("Cargar imagen para analizar")

archivo = st.file_uploader(
    "Selecciona una imagen de una superficie metálica",
    type=["jpg", "jpeg", "png"]
)

if archivo is not None:

    imagen = Image.open(archivo).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Imagen original")
        st.image(imagen, use_container_width=True)

    # -------------------------------------
    # INFERENCIA
    # -------------------------------------

    if st.button("Analizar imagen", type="primary"):

        with st.spinner("Analizando imagen..."):

            inicio = time.perf_counter()

            resultados = modelo.predict(
                source=imagen,
                conf=confianza,
                max_det=100,
                verbose=False
            )

            tiempo = time.perf_counter() - inicio

            resultado = resultados[0]

            imagen_anotada = resultado.plot()
            cantidad = len(resultado.boxes)

        # ---------------------------------
        # RESULTADOS VISUALES
        # ---------------------------------

        with col2:
            st.markdown("### Resultado de detección")
            st.image(
                imagen_anotada[:, :, ::-1],
                channels="RGB",
                use_container_width=True
            )

        st.divider()
        st.subheader("Resumen del análisis")

        c1, c2, c3 = st.columns(3)

        c1.metric("Defectos detectados", cantidad)
        c2.metric("Tiempo de inferencia", f"{tiempo:.4f} s")
        c3.metric("Confianza mínima", f"{confianza:.2f}")

        # ---------------------------------
        # TABLA DE DETECCIONES
        # ---------------------------------

        if cantidad > 0:

            datos = []

            for caja in resultado.boxes:

                clase_id = int(caja.cls[0])
                confianza_det = float(caja.conf[0])

                x1, y1, x2, y2 = caja.xyxy[0].tolist()

                datos.append({
                    "Defecto": CLASES[clase_id],
                    "Confianza": round(confianza_det, 4),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2)
                })

            df = pd.DataFrame(datos)

            st.subheader("Detalle de defectos identificados")
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "Descargar resultados CSV",
                data=csv,
                file_name="resultados_deteccion.csv",
                mime="text/csv"
            )

            imagen_descarga = Image.fromarray(
                imagen_anotada[:, :, ::-1]
            )

            from io import BytesIO

            buffer = BytesIO()
            imagen_descarga.save(buffer, format="PNG")

            st.download_button(
                "Descargar imagen procesada",
                data=buffer.getvalue(),
                file_name="imagen_deteccion.png",
                mime="image/png"
            )

        else:
            st.warning(
                "No se detectaron defectos con el umbral seleccionado."
            )

# -----------------------------------------
# INFORMACIÓN DEL PROYECTO
# -----------------------------------------

with st.expander("Información del modelo"):

    st.markdown("""
    **Arquitectura:** YOLO11n

    **Dataset:** NEU-DET

    **Número de clases:** 6

    **Clases detectables:**
    - Crazing
    - Inclusion
    - Patches
    - Pitted surface
    - Rolled-in scale
    - Scratches

    **Modelo:** pesos entrenados y optimizados mediante
    el proceso experimental del proyecto.
    """)
