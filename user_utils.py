import numpy as np
import cv2
import speech_recognition as sr
import json
import face_recognition
import numpy as np
import pyttsx3
import tkinter as tk
from tkinter import simpledialog, messagebox

# Ruta a las imágenes registradas
# --- Autenticación facial con encodings ---
DB_JSON = "usuarios.json"
engine = pyttsx3.init()


def cargar_usuarios():
    try:
        with open(DB_JSON, 'r') as file:
            usuarios = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        usuarios = []
    return usuarios


def guardar_usuarios(usuarios):
    with open(DB_JSON, 'w') as file:
        json.dump(usuarios, file)

def detectar_rostro(frame):
    """Detecta rostros en el frame y devuelve ubicaciones y encodings."""
    face_locations = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_locations)
    return face_locations, face_encodings

def registrar_usuario():
    """
    Ventana GUI para registrar un nuevo usuario con reconocimiento facial.
    """
    usuarios = cargar_usuarios()

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Registro de Usuario")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Mostrar frame
        cv2.imshow("Registro de Usuario", frame)
        key = cv2.waitKey(1)
        if key == 27:  # ESC para salir
            break

        # Intentar detectar rostro
        locs, encs = detectar_rostro(frame)
        if encs:
            # Procesamos primer rostro
            new_encoding = encs[0]
            # Comprobar coincidencias
            db_encs = [np.array(u['face_encoding']) for u in usuarios]
            matches = face_recognition.compare_faces(db_encs, new_encoding)
            if True in matches:
                idx = matches.index(True)
                nombre = usuarios[idx]['nombre']
                messagebox.showinfo("Ya Registrado", f"Usuario {nombre} ya existe.")
                break
            else:
                # Pedir nombre mediante diálogo
                root = tk.Tk()
                root.withdraw()
                nombre = simpledialog.askstring("Registro", "Introduce tu nombre:")
                root.destroy()
                if nombre:
                    usuarios.append({
                        'nombre': nombre,
                        'face_encoding': new_encoding.tolist()
                    })
                    guardar_usuarios(usuarios)
                    messagebox.showinfo("Registro Exitoso", f"Usuario {nombre} registrado.")
                break

    cap.release()
    cv2.destroyAllWindows()


def iniciar_sesion():
    """
    Ventana GUI para iniciar sesión por reconocimiento facial.
    """
    usuarios = cargar_usuarios()
    if not usuarios:
        messagebox.showwarning("Sin Usuarios", "No hay usuarios registrados.")
        return False, None

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Inicio de Sesion")
    usuario_actual = None

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow("Inicio de Sesion", frame)
        key = cv2.waitKey(1)
        if key == 27:
            break

        locs, encs = detectar_rostro(frame)
        if encs:
            for encoding in encs:
                db_encs = [np.array(u['face_encoding']) for u in usuarios]
                matches = face_recognition.compare_faces(db_encs, encoding, tolerance=0.45)
                if True in matches:
                    idx = matches.index(True)
                    usuario_actual = usuarios[idx]
                    # Mensaje de bienvenida
                    welcome = f"Bienvenido {usuario_actual['nombre']}"
                    messagebox.showinfo("Login Exitoso", welcome)
                    engine.say(welcome)
                    engine.runAndWait()
                    break
        if usuario_actual:
            break

    cap.release()
    cv2.destroyAllWindows()
    return (usuario_actual is not None), usuario_actual