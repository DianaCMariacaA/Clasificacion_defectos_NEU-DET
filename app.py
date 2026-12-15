
from pathlib import Path
import time

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# Configuración de la aplicación
st.set_page_config(
    page_title="NEU-DET | Detección de defectos",
    page_icon="🔎",
    layout="wide"
)

RUTA_MODELO = Path(__file__).parent / "modelos" / "yolo11n_neu_det_best.pt"


@st.cache_resource
def cargar_modelo():
    return YOLO(str(RUTA_MODELO))


st.title("Sistema de detección de defectos industriales")
st.subheader("Dataset NEU-DET | YOLO11n")

st.write(
    "Carga una imagen de una superficie de acero para identificar "
    "posibles defectos industriales."
)

if not RUTA_MODELO.exists():
    st.error("No se encontró el modelo entrenado.")
    st.info("Verifica que esté dentro de la carpeta modelos.")
    st.stop()

try:
    modelo = cargar_modelo()
    st.success("Modelo YOLO11n cargado correctamente.")
except Exception as error:
    st.error("No fue posible cargar el modelo.")
    st.exception(error)
    st.stop()


imagen_archivo = st.file_uploader(
    "Selecciona una imagen",
    type=["jpg", "jpeg", "png"]
)

confianza = st.slider(
    "Umbral de confianza",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

if imagen_archivo is not None:
    imagen = Image.open(imagen_archivo).convert("RGB")

    

    if st.button("Detectar defectos", type="primary"):
        with st.spinner("Analizando imagen..."):
            inicio = time.time()

            resultados = modelo.predict(
                source=imagen,
                conf=confianza,
                max_det=100,
                verbose=False
            )

            tiempo = time.time() - inicio

        resultado = resultados[0]
        imagen_resultado = resultado.plot()

        st.success("Análisis completado.")

        st.subheader("Comparación de resultados")

        col_original, col_procesada = st.columns(2, gap="medium")

        with col_original:
            st.markdown("**Imagen original**")
            st.image(
                imagen,
                use_container_width=True
            )

        with col_procesada:
            st.markdown("**Imagen procesada**")
            st.image(
                imagen_resultado,
                channels="BGR",
                use_container_width=True
            )

        st.metric("Tiempo de inferencia", f"{tiempo:.3f} segundos")

        if resultado.boxes is not None and len(resultado.boxes) > 0:
            datos = []

            for caja in resultado.boxes:
                clase_id = int(caja.cls[0])
                datos.append({
                    "Defecto": modelo.names[clase_id],
                    "Confianza": round(float(caja.conf[0]), 4),
                    "X1": round(float(caja.xyxy[0][0]), 2),
                    "Y1": round(float(caja.xyxy[0][1]), 2),
                    "X2": round(float(caja.xyxy[0][2]), 2),
                    "Y2": round(float(caja.xyxy[0][3]), 2)
                })

            tabla = pd.DataFrame(datos)

            st.subheader("Detalle de detecciones")
            st.dataframe(tabla, use_container_width=True)

            csv = tabla.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "Descargar resultados CSV",
                data=csv,
                file_name="resultados_neu_det.csv",
                mime="text/csv"
            )

            imagen_bytes = resultado.plot()
            from PIL import Image as PILImage
            import io

            buffer = io.BytesIO()
            PILImage.fromarray(imagen_bytes[:, :, ::-1]).save(
                buffer,
                format="PNG"
            )

            st.download_button(
                "Descargar imagen procesada",
                data=buffer.getvalue(),
                file_name="deteccion_neu_det.png",
                mime="image/png"
            )

        else:
            st.warning("No se detectaron defectos con el umbral seleccionado.")
