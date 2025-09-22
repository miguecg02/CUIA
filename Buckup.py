mport cuia
import numpy as np
import cv2
import math
import speech_recognition as sr
import threading
import json
import os
import face_recognition
import numpy as np
import pyttsx3
from user_utils import registrar_usuario, iniciar_sesion
# Ruta a las imágenes registradas
DB_PATH = "usuarios_registrados"

cam = 0
bk = cuia.bestBackend(cam)

estado_indicador_por_marcador = {}

valoracion_por_marcador = {}
ultima_lectura_por_marcador = {}
usuario_actual_nombre = None
ANCHO_ESTRELLA = 30  # en píxeles
ALTURA_LINEA = 30    # altura de la línea de texto


mostrar_modelos = False  # Variable global que indica si se deben mostrar modelos 




def draw_star(img, center, radius, color, filled=True):
    """
    Dibuja una estrella de 5 puntas en `img`.
    - center: (x, y) centro de la estrella.
    - radius: radio exterior de la estrella (desde el centro hasta cada punta).
    - color: color BGR de la estrella.
    - filled: si True, pinta la estrella rellena; si False, sólo el contorno.
    """
    cx, cy = center
    pts = []
    # El ángulo entre puntas exteriores = 72°, entre una punta exterior y la siguiente interior = 36°
    for i in range(10):
        # Para i par → vértice exterior; i impar → vértice interior
        angle_deg = 90 + i * 36
        angle_rad = math.radians(angle_deg)
        if i % 2 == 0:
            # Punta exterior
            r = radius
        else:
            # Punto interior: radio interior = radius * factor (aprox 0.382)
            r = radius * 0.382
        x = cx + r * math.cos(angle_rad)
        y = cy - r * math.sin(angle_rad)
        pts.append((int(x), int(y)))
    pts = np.array([pts], dtype=np.int32)
    if filled:
        cv2.fillPoly(img, pts, color)
    else:
        cv2.polylines(img, pts, isClosed=True, color=color, thickness=2)

# Obtenemos el alto y ancho de los frames capturados por la cámara
webcam = cv2.VideoCapture(cam,bk)
ancho = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(webcam.get(cv2.CAP_PROP_FRAME_HEIGHT))
webcam.release()

try:
    # Importamos la matriz característica de la cámara y sus coeficientes de distorsión del fichero de calibrado
    import camara
    cameraMatrix = camara.cameraMatrix
    distCoeffs = camara.distCoeffs
except ImportError:
    # Si la cámara no estaba calibrada suponemos que no presenta distorsiones
    cameraMatrix = np.array([[ 1000,    0, ancho/2],
                             [    0, 1000,  alto/2],
                             [    0,    0,       1]])
    distCoeffs = np.zeros((5, 1)) 



# --- Autenticación facial con encodings ---
DB_JSON = "usuarios.json"
engine = pyttsx3.init()
usuario_actual_nombre = None
estado_indicador_por_marcador = {}


def ruta_estado_usuario():
    """
    Devuelve el nombre del JSON de estado para el usuario auténticado.
    """
    safe_name = usuario_actual_nombre.replace(" ", "_")
    return f"estado_indicadores_{safe_name}.json"






def manejar_autenticacion():
    global usuario_actual_nombre
    logged_in, user = iniciar_sesion()
    if not logged_in:
        print("No se encontró el usuario. Registrando nuevo usuario.")
        engine.say("No se encontró el usuario. Registrando nuevo usuario.")
        engine.runAndWait()
        registrar_usuario()
        logged_in, user = iniciar_sesion()

    # Si `user` es un dict, extraemos su campo "nombre"
    if isinstance(user, dict):
        if "nombre" in user:
            usuario_actual_nombre = user["nombre"]
        elif "usuario" in user:
            usuario_actual_nombre = user["usuario"]
        elif "username" in user:
            usuario_actual_nombre = user["username"]
        else:
            usuario_actual_nombre = str(user)
    else:
        usuario_actual_nombre = user

    print(f"Usuario actual: {usuario_actual_nombre}")


# --- INICIO: autenticación ---
manejar_autenticacion()



# Cargar los modelos 3D
modelo1 = cuia.modeloGLTF('Modelos/el_principito_-_planeta_madre.glb')
modelo1.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo1.escalar(0.02)  # Escalado uniforme del modelo
modelo1.flotar()  # Sitúa el modelo en el rango positivo del eje Z

# Reproducimos las animaciones que haya en el primer modelo
lista_animaciones1 = modelo1.animaciones()
if len(lista_animaciones1) > 0:
    modelo1.animar(lista_animaciones1[0])


# Cargar los modelos 3D
modelo4 = cuia.modeloGLTF('Modelos/nimbus_2000.glb')
modelo4.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo4.escalar(0.6)  # Escalado uniforme del modelo
modelo4.flotar()  # Sitúa el modelo en el rango positivo del eje Z

# Cargar el segundo modelo (Harry's Wand)
modelo2 = cuia.modeloGLTF('Modelos/harrys_wand.glb')
modelo2.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo2.escalar(0.6)  # Escalado uniforme del modelo
modelo2.flotar()  # Sitúa el modelo en el rango positivo del eje Z

modelo3 = cuia.modeloGLTF('Modelos/golden_snitch__harry_potter.glb')
modelo3.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo3.escalar(0.6)  # Escalado uniforme del modelo
modelo3.flotar()

modelo5 = cuia.modeloGLTF('Modelos/el_principito.glb')
modelo5.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo5.escalar(0.05)  # Escalado uniforme del modelo
modelo5.flotar()  # Sitúa el modelo en el rango positivo del eje Z


modelo6 = cuia.modeloGLTF('Modelos/escena_2_principito.glb')
modelo6.rotar((np.pi/2.0, 0, 0))  # Rotar el modelo
modelo6.escalar(0.05)  # Escalado uniforme del modelo
modelo6.flotar() 

modelos_por_marcador = {
    0: [modelo1, modelo5, modelo6],  # Marcador 0
    1: [modelo2, modelo3, modelo4]   # Marcador 1
}
import random

indice_modelo = {
    0: 0,
    1: 0
}


def actualizar_estado(marker_id, estado):
    estado_indicador_por_marcador[marker_id] = estado
    print(f"Marcador {marker_id} actualizado a {estado}.")
    guardar_estado()

def guardar_estado():
    nombre_fichero = ruta_estado_usuario()

    # Aseguramos que las claves sean int de Python (no numpy.int32)
    estados_convertido = {int(k): v for k, v in estado_indicador_por_marcador.items()}
    valoraciones_convertido = {int(k): int(v) for k, v in valoracion_por_marcador.items()}
    lecturas_convertido = {int(k): str(v) for k, v in ultima_lectura_por_marcador.items()}

    datos_guardar = {
        "estados": estados_convertido,
        "valoraciones": valoraciones_convertido,
        "lecturas": lecturas_convertido
    }

    try:
        with open(nombre_fichero, "w", encoding="utf-8") as f:
            json.dump(datos_guardar, f, ensure_ascii=False, indent=4)
        print(f"Estado guardado en {nombre_fichero}: {lecturas_convertido}")
    except Exception as e:
        print(f"Error al guardar el estado en {nombre_fichero}: {e}")

def cargar_estado():
    global estado_indicador_por_marcador, valoracion_por_marcador, ultima_lectura_por_marcador
    nombre_fichero = ruta_estado_usuario()

    try:
        with open(nombre_fichero, "r", encoding="utf-8") as f:
            datos = json.load(f)

        estados = datos.get("estados", {})
        valoraciones = datos.get("valoraciones", {})
        lecturas = datos.get("lecturas", {})

        estado_indicador_por_marcador = {int(k): v for k, v in estados.items()}
        valoracion_por_marcador = {int(k): int(v) for k, v in valoraciones.items()}
        ultima_lectura_por_marcador = {int(k): str(v) for k, v in lecturas.items()}

        print(f"Estado y lecturas cargados desde {nombre_fichero}: {ultima_lectura_por_marcador}")
    except FileNotFoundError:
        print(f"No se encontró {nombre_fichero}. Inicializando valores por defecto.")
        # Si no existe aún, ponemos 'Nunca' para cada marcador conocido
        estado_indicador_por_marcador = {0: "NO LEIDO", 1: "NO LEIDO"}
        valoracion_por_marcador = {0: 0, 1: 0}
        ultima_lectura_por_marcador = {0: "Nunca", 1: "Nunca"}
        print("Inicializado con 'Nunca' para lecturas.")
    except json.JSONDecodeError as e:
        print(f"Error al leer {nombre_fichero}: {e}. Reinicializando estado.")
        estado_indicador_por_marcador = {0: "NO LEIDO", 1: "NO LEIDO"}
        valoracion_por_marcador = {0: 0, 1: 0}
        ultima_lectura_por_marcador = {0: "Nunca", 1: "Nunca"}

cargar_estado()

marcadores_visibles = set()  # Se actualizará en cada frame

def escuchar_comando():
    global mostrar_modelos, indice_modelo, marcadores_visibles, comandos_habilitados
    r = sr.Recognizer()
    with sr.Microphone() as source:
     
        while True:
            try:
                audio = r.listen(source, timeout=1, phrase_time_limit=3)
                texto = r.recognize_google(audio, language="es-ES").lower()
                print("Has dicho:", texto)

                if "muéstrame" in texto:
                    mostrar_modelos = True
                    print("Comando 'muéstrame' detectado.")
                elif "desaparece" in texto:
                    mostrar_modelos = False
                    print("Comando 'desaparece' detectado.")
                elif "siguiente" in texto:
                    for marker_id in marcadores_visibles:
                        modelos = modelos_por_marcador.get(marker_id, [])
                        if modelos:
                            indice_modelo[marker_id] = (indice_modelo[marker_id] + 1) % len(modelos)
                            print(f"Marcador {marker_id} cambia a modelo {indice_modelo[marker_id]}")
                elif "leído" in texto:
                    if len(marcadores_visibles) == 0:
                        print("No hay marcadores visibles para marcar como LEÍDO.")
                    for marker_id in marcadores_visibles:
                        estado_indicador_por_marcador[marker_id] = "LEIDO"
                        actualizar_estado(marker_id, "LEIDO")
                        print(f"Marcador {marker_id} marcado como LEÍDO.")
                    guardar_estado()
            
            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                continue
            except sr.RequestError as e:
                print("Error con el servicio de reconocimiento:", e)


def dibujar_indicadores(frame, pose):
    """
    Para cada marcador detectado en 'pose', dibuja:
      1) Texto “Libro X: LEÍDO/NO LEÍDO” en rojo/verde.
      2) Texto “Precio: XX.XX€” justo debajo.
      3) Si mostrar_modelos == True, dibuja 5 estrellas (rellenas = puntuación, vacías = resto).
         Además, calcula rectángulos aproximados para cada estrella y los almacena en rects_estrellas.
    """
    global mostrar_modelos, precios_por_marcador, valoracion_por_marcador

    if pose is None:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    grosor = 2
    tam_letra = 0.7
    offset_y = 30  # Espacio vertical entre líneas de texto

    # Limpiamos rects_estrellas previo si existe
    if hasattr(dibujar_indicadores, "rects_estrellas"):
        dibujar_indicadores.rects_estrellas.clear()
    else:
        dibujar_indicadores.rects_estrellas = {}

    for idx, marker_id in enumerate(pose.keys()):
        # 1) Estado “LEÍDO” o “NO LEÍDO”
        estado = estado_indicador_por_marcador.get(marker_id, "NO LEIDO")
        color_texto = (0, 255, 0) if estado == "LEIDO" else (0, 0, 255)

        if marker_id == 0:
            nombre_libro = "El principito"
        else:
            nombre_libro = "Harry Potter"

        # Posición base para este marcador
        x0 = 10
        y0 = 30 + idx * (offset_y * 3)

        texto_estado = f"Libro {nombre_libro}: {estado}"
        cv2.putText(frame, texto_estado, (x0, y0), font, tam_letra, color_texto, grosor)

        # 2) Última fecha de lectura (cuando se detectó el marcador)
        fecha_lectura = ultima_lectura_por_marcador.get(marker_id, "Nunca")
        texto_lectura = f"Ultima lectura: {fecha_lectura}"
        cv2.putText(frame, texto_lectura, (x0, y0 + offset_y), font, tam_letra, (255, 255, 0), grosor)

        # 3) Dibujar 5 estrellas si corresponde
        if mostrar_modelos:
            valoracion = valoracion_por_marcador.get(marker_id, 0)
            # Coordenadas de la primera estrella:
            #   La estrella tendrá radio R, y el centro en (cx, cy)
            R = 15  # radio exterior de cada estrella
            # Queremos que la fila de estrellas quede unos píxeles más abajo
            y_st = y0 + 2 * offset_y + R
            dibujar_indicadores.rects_estrellas[marker_id] = []

            for i in range(5):
                # Calculamos centro de la i-ésima estrella
                x_st = x0 + i * (2 * R + 10) + R  # separadas por 10px entre radios
                center = (x_st, y_st)

                if i < valoracion:
                    # Estrella rellena en color amarillo
                    draw_star(frame, center, R, (0, 215, 255), filled=True)
                else:
                    # Estrella vacía (sólo contorno) en gris claro
                    draw_star(frame, center, R, (200, 200, 200), filled=False)

                # Guardamos el rectángulo aproximado para clic: (x, y, w, h)
                # Como centro=(x_st, y_st), el rect sería
                x_rect = x_st - R
                y_rect = y_st - R
                w_rect = 2 * R
                h_rect = 2 * R
                dibujar_indicadores.rects_estrellas[marker_id].append((x_rect, y_rect, w_rect, h_rect))

    return frame

marcador_clicado = None
estrella_clicada = None

def manejador_mouse(event, x, y, flags, param):
    global valoracion_por_marcador
    if event == cv2.EVENT_LBUTTONDOWN:
       
        if hasattr(dibujar_indicadores, "rects_estrellas"):
            for marker_id, rects in dibujar_indicadores.rects_estrellas.items():
                for idx_estrella, (rx, ry, rw, rh) in enumerate(rects):
                    # Si el clic (x, y) está dentro de este rect:
                    if (rx <= x <= rx + rw) and (ry <= y <= ry + rh):
                     
                        nueva_val = idx_estrella + 1
                        valoracion_por_marcador[marker_id] = nueva_val
                        print(f"Marcador {marker_id} valorado con {nueva_val} estrellas.")
                        guardar_estado()  # Guardamos  en el JSON
                        return

                    
# Función para convertir la matriz de OpenCV a la matriz de PyGFX
def fromOpencvToPygfx(rvec, tvec):
    pose = np.eye(4)
    pose[0:3,3] = tvec.T
    pose[0:3,0:3] = cv2.Rodrigues(rvec)[0]
    pose[1:3] *= -1  # Inversión de los ejes Y y Z
    pose = np.linalg.inv(pose)
    return(pose)

# Calcular el campo de visión (FOV)
def fov(cameraMatrix, ancho, alto):
    if ancho > alto:
        f = cameraMatrix[1, 1]
        fov_rad = 2 * np.arctan(alto / (2 * f))
    else:
        f = cameraMatrix[0, 0]
        fov_rad = 2 * np.arctan(ancho / (2 * f))
    return np.rad2deg(fov_rad)

# Crear la escena en PyGFX
escena = cuia.escenaPYGFX(fov(cameraMatrix, ancho, alto), ancho, alto)


ar = cuia.myVideo(cam, bk)  # Iniciamos un objeto myVideo

# Configuración del diccionario de ArUco
diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
detector = cv2.aruco.ArucoDetector(diccionario)

# Función para detectar la pose de los marcadores ArUco
def detectarPose(frame, tam): # tam es el tamaño en metros del marcador
    bboxs, ids, rechazados = detector.detectMarkers(frame)
    if ids is not None:
        objPoints = np.array([[-tam/2.0, tam/2.0, 0.0],
                              [tam/2.0, tam/2.0, 0.0],
                              [tam/2.0, -tam/2.0, 0.0],
                              [-tam/2.0, -tam/2.0, 0.0]])
        resultado = {}
        for i in range(len(ids)):
                ret, rvec, tvec = cv2.solvePnP(objPoints, bboxs[i], cameraMatrix, distCoeffs)
                if ret:
                    resultado[ids[i][0]] = (rvec, tvec)
        return((True, resultado))
    return((False, None))

def eliminar_modelo(self, modelo):
    if modelo.model_obj in self.scene:
        self.scene.remove(modelo.model_obj)
    if modelo.skeleton_helper in self.scene:
        self.scene.remove(modelo.skeleton_helper)
    modelo.model_obj = None

def actualizar(self, nuevo_modelo):
    # Eliminar el modelo anterior si existe
    if hasattr(self, 'modelo_actual') and self.modelo_actual is not None:
        self.eliminar_modelo(self.modelo_actual)
    
    # Agregar el nuevo modelo a la escena
    self.agregar_modelo(nuevo_modelo)
    self.modelo_actual = nuevo_modelo  #

# Función principal de realidad aumentada
from datetime import datetime

def realidadMixta(frame):
    global mostrar_modelos, marcadores_visibles, ultima_lectura_por_marcador

    ret, pose = detectarPose(frame, 0.19)
    marcadores_visibles = set()

    if ret and pose and mostrar_modelos:
        escena.scene.clear()
        for marker_id_np, (rvec, tvec) in pose.items():
            if rvec is None or tvec is None:
                continue

            # Convertir marker_id a int puro de Python
            marker_id = int(marker_id_np)

            # Crear el string de fecha/hora
            ahora = datetime.now().strftime("%d/%m/%Y %H:%M")

            # Guardar en el diccionario con clave int, valor str
            ultima_lectura_por_marcador[marker_id] = ahora

            guardar_estado()

            marcadores_visibles.add(marker_id)
            M = fromOpencvToPygfx(rvec, tvec)
            escena.actualizar_camara(M)

            modelos = modelos_por_marcador.get(marker_id, [])
            if modelos:
                modelo = modelos[indice_modelo[marker_id]]
                escena.agregar_modelo(modelo)
                escena.ilumina_modelo(modelo)

        escena.iluminar()
        imagen_render = escena.render()
        imagen_render_bgr = cv2.cvtColor(imagen_render, cv2.COLOR_RGBA2BGRA)
        resultado = cuia.alphaBlending(imagen_render_bgr, frame)
    else:
        resultado = frame

    resultado = dibujar_indicadores(resultado, pose if pose else {})
    return resultado




# Establecer el proceso de video
ar.process = cargar_estado
hilo_voz = threading.Thread(target=escuchar_comando, daemon=True)
hilo_voz.start()
ar.process = realidadMixta


try:
    cv2.namedWindow("AR")
    cv2.setMouseCallback("AR", manejador_mouse)
    ar.play("AR", key=ord(' '))
finally:
    guardar_estado()
    ar.release()
