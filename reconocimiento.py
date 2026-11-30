# Sign Voice - Reconocimiento de señas en tiempo real con la cámara web
# Requisitos (una sola vez, en la terminal):  pip install ultralytics
# Ejecutar:                                   python reconocimiento.py
# Teclas:  Q = salir | C = borrar todo | ESPACIO = separar palabras | B = borrar última letra

import cv2                      # cámara y ventanas
from ultralytics import YOLO    # modelo YOLO

modelo = YOLO("best.pt")        # carga el modelo entrenado en Colab (misma carpeta)

camara = cv2.VideoCapture(0)    # abre la cámara (0 = cámara principal)
if not camara.isOpened():       # si no se pudo abrir...
    print("No se pudo abrir la cámara. Prueba cambiando 0 por 1.")
    exit()

CONFIANZA = 0.60                # solo acepta predicciones con 60 % o más
FRAMES_ESTABLES = 15            # la seña debe mantenerse 15 cuadros seguidos (~0.5 s)

texto = []                      # letras reconocidas
ultima = None                   # seña vista en el cuadro anterior
contador = 0                    # cuántos cuadros seguidos se ve la misma seña
agregada = False                # evita escribir la misma seña muchas veces

while True:
    ok, frame = camara.read()   # lee un cuadro de la cámara
    if not ok:
        break

    r = modelo.predict(frame, conf=CONFIANZA, verbose=False)[0]   # predice
    imagen = r.plot()           # dibuja cajas, nombre y confianza

    seña = None
    if len(r.boxes) > 0:                          # ¿detectó algo?
        mejor = r.boxes.conf.argmax()             # la detección más segura
        seña = r.names[int(r.boxes.cls[mejor])]   # nombre de la clase (ej. "HOLA")

    if seña is not None and seña == ultima:       # la misma seña que antes
        contador += 1
    else:                                         # cambió la seña o desapareció
        contador = 0
        agregada = False
    ultima = seña

    if seña and contador >= FRAMES_ESTABLES and not agregada:   # seña estable
        texto.append(seña)                        # la agrega al texto
        agregada = True                           # no repetir hasta que cambie

    frase = "".join(texto)[-30:]                  # junta las letras (HOLA) y muestra los últimos 30 caracteres
    cv2.rectangle(imagen, (0, imagen.shape[0] - 50), (imagen.shape[1], imagen.shape[0]), (0, 0, 0), -1)
    cv2.putText(imagen, frase, (10, imagen.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Sign Voice - Lengua de Senas Peruana", imagen)   # muestra la ventana

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):         # Q: salir
        break
    elif tecla == ord("c"):       # C: borrar texto
        texto = []
    elif tecla == ord(" "):       # ESPACIO: separa palabras
        texto.append(" ")
    elif tecla == ord("b"):       # B: borra la última letra (si se equivocó)
        if texto:
            texto.pop()

camara.release()                  # libera la cámara
cv2.destroyAllWindows()           # cierra la ventana
