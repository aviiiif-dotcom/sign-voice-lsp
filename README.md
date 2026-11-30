# sign-voice-lsp
Detección y traducción de Lengua de Señas Peruana (LSP) en tiempo real con YOLO
# Sign Voice (LSP)

Sistema de detección y traducción de señas de la Lengua de Señas Peruana (LSP) a texto en tiempo real utilizando visión por computadora con **YOLO** (`ultralytics`).

## Archivos del repositorio
- `reconocimiento.py`: Script principal para ejecutar el reconocimiento de señas y traducción/salida de texto.
- `best.pt`: Pesos del modelo YOLO entrenado en Google Colab con el dataset de la Lengua de Señas Peruana (LSP).

## Requisitos y entorno
- Entorno en Python (o Google Colab con **GPU** habilitada para entrenamiento/pruebas rápidas y cámara web para pruebas en vivo).
- Librerías principales: `ultralytics`, `opencv-python`, `matplotlib`, `pyyaml`.

## Instrucciones de ejecución
1. Descarga o clona este repositorio y asegúrate de que `reconocimiento.py` y `best.pt` estén accesibles en tu entorno.
2. Verifica que las librerías necesarias (`ultralytics`, `opencv-python`, `matplotlib`, `pyyaml`) estén instaladas.
3. Si vas a reentrenar o probar con el dataset de Roboflow (2,600 imágenes en `.zip`), cárgalo en Google Colab con GPU activa.
4. Ejecuta `reconocimiento.py` para cargar `best.pt` y realizar el reconocimiento de señas.

## Notas de evaluación y pruebas
- En validación (286 imágenes), el modelo obtuvo precisión de `0.989`, recall de `1.000`, mAP@50 de `1.000`, mAP@50-95 de `1.000` y `4.2 ms` promedio por imagen.
- En pruebas en cámara en vivo, factores como baja iluminación, contraluz, distancia al lente, fondos cargados o accesorios en las manos pueden afectar la detección.
