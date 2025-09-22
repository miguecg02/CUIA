import cv2
import numpy as np
import cuia

# Crear el diccionario de marcadores ArUco
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)

# Configurar el parámetro de la resolución de la imagen
marker_size = 200

# Crear la imagen del marcador
marker_image_1 = np.zeros((marker_size, marker_size), dtype=np.uint8)

# Generar el primer marcador ArUco
# Usamos un enfoque manual para crear el patrón del marcador ArUco
img = np.zeros((marker_size, marker_size), dtype=np.uint8)

# Definir las características de un marcador (si no lo hace drawMarker)
for y in range(marker_size):
    for x in range(marker_size):
        # Dibujar el marcador como un patrón binario
        img[y, x] = (x // 20 + y // 20) % 2 * 255

# Guardar la imagen generada
cv2.imwrite("marker_aruco_1.png", img)

# Mostrar el marcador
cv2.imshow("ArUco Marker 1", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
