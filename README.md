
# Sistema de detección de defectos industriales NEU-DET

Aplicación web desarrollada con Streamlit para detectar defectos superficiales en acero mediante un modelo YOLO11n previamente entrenado.

## Clases detectadas

- Crazing
- Inclusion
- Patches
- Pitted Surface
- Rolled-in Scale
- Scratches

## Tecnologías

- Python
- Streamlit
- Ultralytics YOLO11n
- Pillow
- Pandas

## Funcionamiento

1. Cargar una imagen JPG, JPEG o PNG.
2. Seleccionar el umbral de confianza.
3. Ejecutar la detección.
4. Visualizar los defectos identificados.
5. Consultar y descargar los resultados en CSV.
6. Descargar la imagen procesada.

## Modelo

El modelo entrenado se encuentra en:

`modelos/yolo11n_neu_det_best.pt`
