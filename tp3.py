import os
import glob
import cv2
import numpy as np

# =============================================================================
# PARÁMETROS (calibrar con debug_frame() mirando algunos frames)
# =============================================================================
ESCALA = 0.5                      # se segmenta sobre el frame reducido (más rápido)
ROJO_BAJO_1, ROJO_ALTO_1 = (0, 80, 50), (10, 255, 255)     # rojo cerca de H=0
ROJO_BAJO_2, ROJO_ALTO_2 = (160, 80, 50), (180, 255, 255)  # rojo cerca de H=180
BLANCO_BAJO, BLANCO_ALTO = (0, 0, 160), (180, 80, 255)     # puntos: S baja, V alto
AREA_DADO_MIN = 0.0009
AREA_DADO_MAX = 0.003
TOL_MOV = 2.0                     # px (frame reducido) que puede moverse un centroide entre frames
SEG_QUIETO = 0.5                  # segundos mínimos de reposo para aceptar el tramo


# =============================================================================
# SEGMENTACIÓN Y DESCRIPTORES
# =============================================================================
def rellenar_huecos(mask):
    """Rellena huecos de una máscara binaria (floodFill desde el borde)."""
    h, w = mask.shape
    aux = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # garantiza fondo en (0,0)
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(aux, ff, (0, 0), 255)          # pinta el fondo conectado al borde
    huecos = cv2.bitwise_not(aux)[1:-1, 1:-1]    # lo que no se pintó son los huecos
    return cv2.bitwise_or(mask, huecos)

def mascara_papel(img_bgr):
    """Región del papel verde (con los dados adentro rellenados)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    verde = cv2.inRange(hsv, (40, 60, 50), (95, 255, 255))
    verde = cv2.morphologyEx(verde, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(verde)
    mayor = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])   # el papel es el blob verde más grande
    papel = np.uint8(labels == mayor) * 255
    return rellenar_huecos(papel)                        # los dados son huecos del papel

def segmentar_dados(img_bgr):
    """Máscara binaria de los dados rojos."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, ROJO_BAJO_1, ROJO_ALTO_1) | cv2.inRange(hsv, ROJO_BAJO_2, ROJO_ALTO_2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))   # ruido
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))  # cierra el cuerpo
    m = cv2.bitwise_and(m, mascara_papel(img_bgr)) # Region dentro del papel verde
    return rellenar_huecos(m)   # los puntos blancos quedaban como huecos


def detectar_dados(mask):
    """Componentes conectadas filtradas por área, relación de aspecto y extent."""
    area_img = mask.shape[0] * mask.shape[1]
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dados = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (AREA_DADO_MIN * area_img < a < AREA_DADO_MAX * area_img):
            continue                      # descarta ruido y la mano (mucho más grande)
        if not (0.6 < w / h < 1.6):
            continue                      # el dado visto desde arriba es aprox. cuadrado
        if a / (w * h) < 0.45:
            continue                      # extent: un cuadrado girado 45° da 0.5
        dados.append({'bbox': (x, y, w, h), 'centro': cents[i]})
    return dados


def contar_puntos(frame, bbox):
    """Cuenta los puntos blancos dentro del bounding box (frame en resolución original)."""
    x, y, w, h = bbox
    crop = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, BLANCO_BAJO, BLANCO_ALTO)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area_bbox = w * h
    puntos = 0
    for c in contornos:
        a = cv2.contourArea(c)
        p = cv2.arcLength(c, True)
        if p == 0:
            continue
        if not (0.004 * area_bbox < a < 0.06 * area_bbox):
            continue                      # tamaño de punto relativo al dado
        circularidad = 4 * np.pi * a / p ** 2
        if circularidad > 0.6:            # descarta reflejos alargados en los bordes
            puntos += 1
    return puntos


# =============================================================================
# PASADA 1: análisis
# =============================================================================
def analizar_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    detecciones = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, None, fx=ESCALA, fy=ESCALA)
        dados = detectar_dados(segmentar_dados(small))
        for d in dados:
            x, y, w, h = d['bbox']
            x, y, w, h = (int(round(v / ESCALA)) for v in (x, y, w, h))
            d['bbox_full'] = (x, y, min(w, W - x), min(h, H - y))
        if len(dados) == 5:               # solo vale la pena contar si están los 5
            for d in dados:
                d['valor'] = contar_puntos(frame, d['bbox_full'])
        detecciones.append(dados)
    cap.release()
    return detecciones, fps


def segmentos_quietos(detecciones, fps):
    """Tramos de frames consecutivos con 5 dados que no se mueven."""
    n = len(detecciones)
    quieto = np.zeros(n, bool)            # quieto[i]: frame i igual al i-1
    for i in range(1, n):
        a, b = detecciones[i - 1], detecciones[i]
        if len(a) != 5 or len(b) != 5:
            continue
        ca = np.array([d['centro'] for d in a])
        cb = np.array([d['centro'] for d in b])
        dist = np.linalg.norm(cb[:, None, :] - ca[None, :, :], axis=2)
        quieto[i] = np.all(dist.min(axis=1) < TOL_MOV)

    min_len = max(1, int(SEG_QUIETO * fps))
    segs, i = [], 0
    while i < n:
        if quieto[i]:
            j = i
            while j + 1 < n and quieto[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                segs.append((i - 1, j))   # el frame i-1 también estaba quieto
            i = j + 1
        else:
            i += 1
    return segs


def resultado_segmento(detecciones, ini, fin):
    """IDs de izquierda a derecha y valor por votación en todo el tramo."""
    ref = sorted(detecciones[ini], key=lambda d: d['centro'][0])
    ref_c = np.array([d['centro'] for d in ref])
    votos = [[] for _ in range(5)]
    for f in range(ini, fin + 1):
        for d in detecciones[f]:
            k = int(np.argmin(np.linalg.norm(ref_c - d['centro'], axis=1)))
            if 1 <= d['valor'] <= 6:
                votos[k].append(d['valor'])
    dados = []
    for k in range(5):
        valor = int(np.bincount(votos[k]).argmax()) if votos[k] else 0
        dados.append({'id': k + 1, 'bbox': ref[k]['bbox_full'], 'valor': valor})
    return dados


# =============================================================================
# PASADA 2: video de salida
# =============================================================================
def dibujar_etiqueta(frame, bbox, texto, color=(255, 0, 0)):
    """Dibuja el bounding box y una etiqueta proporcional al dado, siempre dentro del frame."""
    H, W = frame.shape[:2]
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw1, _), _ = cv2.getTextSize(texto, font, 1.0, 2)
    escala = float(np.clip(w / tw1, 0.5, 1.2))      # el texto mide aprox. lo mismo que el dado
    grosor = max(1, int(round(2 * escala)))
    (tw, th), base = cv2.getTextSize(texto, font, escala, grosor)

    tx, ty = x, y - 6                               # por defecto: arriba del dado
    if ty - th < 0:                                 # no entra arriba -> abajo
        ty = y + h + th + 6
    tx = int(np.clip(tx, 0, W - tw))                # que no se salga por los costados
    ty = int(np.clip(ty, th, H - base))             # ni por arriba/abajo

    cv2.rectangle(frame, (tx - 2, ty - th - 2), (tx + tw + 2, ty + base), (255, 255, 255), -1)
    cv2.putText(frame, texto, (tx, ty), font, escala, color, grosor, cv2.LINE_AA)

def generar_video(path_in, path_out, resultados):
    cap = cv2.VideoCapture(path_in)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter(path_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    esc_txt = H / 720                     # tamaño de texto proporcional a la resolución
    grosor = max(2, int(2 * esc_txt))
    f = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        for ini, fin, dados in resultados:
            if ini <= f <= fin:
                for d in dados:
                    dibujar_etiqueta(frame, d['bbox'], f"D{d['id']}-{d['valor']}")
        out.write(frame)
        cv2.putText(frame, f"frame {f}", (20, int(60 * esc_txt)),
            cv2.FONT_HERSHEY_SIMPLEX, esc_txt * 1.5, (0, 0, 255), grosor)
        f += 1
    cap.release()
    out.release()


# =============================================================================
# AYUDA PARA CALIBRAR
# =============================================================================
def debug_frame(path, n_frame):
    """Muestra la máscara de un frame e imprime las áreas relativas de cada blob."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frame)
    ret, frame = cap.read()
    cap.release()
    small = cv2.resize(frame, None, fx=ESCALA, fy=ESCALA)
    mask = segmentar_dados(small)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    area_img = mask.shape[0] * mask.shape[1]
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        print(f"blob {i}: area={a / area_img:.5f}  w/h={w / h:.2f}  extent={a / (w * h):.2f}")
    cv2.imshow('frame', small)
    cv2.imshow('mascara', mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def debug_puntos(path, n_frame):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frame)
    ret, frame = cap.read()
    cap.release()
    small = cv2.resize(frame, None, fx=ESCALA, fy=ESCALA)
    dados = detectar_dados(segmentar_dados(small))
    for i, d in enumerate(dados):
        x, y, w, h = (int(round(v / ESCALA)) for v in d['bbox'])
        crop = frame[y:y + h, x:x + w]
        m = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), BLANCO_BAJO, BLANCO_ALTO)
        print(f"dado {i}: bbox={w}x{h}px  puntos={contar_puntos(frame, (x, y, w, h))}")
        cv2.imshow(f'dado {i}', cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
        cv2.imshow(f'blancos {i}', cv2.resize(m, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def debug_bordes(detecciones, ini, fin, margen=12):
    for f in list(range(max(1, ini - margen), ini + 3)) + [None] + \
             list(range(fin - 2, min(len(detecciones), fin + margen))):
        if f is None:
            print("   ...")
            continue
        a, b = detecciones[f - 1], detecciones[f]
        mov = "-"
        if len(a) == 5 and len(b) == 5:
            ca = np.array([d['centro'] for d in a])
            cb = np.array([d['centro'] for d in b])
            dist = np.linalg.norm(cb[:, None, :] - ca[None, :, :], axis=2)
            mov = f"{dist.min(axis=1).max():.2f}px"
        print(f"  frame {f:4d}: dados={len(b)}  mov_max={mov}")

#debug_puntos('videos/tirada_1.mp4', 66)


# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    #debug_frame('videos/tirada_1.mp4', 66)   # <- descomentar para calibrar
    os.makedirs('resultados', exist_ok=True)
    for path in sorted(glob.glob('videos/tirada_*.mp4')):
        nombre = os.path.splitext(os.path.basename(path))[0]
        detecciones, fps = analizar_video(path)
        segs = segmentos_quietos(detecciones, fps)
        print(f"\n=== {nombre} ===")
        if not segs:
            print("  No se detectaron dados en reposo (revisar parámetros).")
        resultados = []
        for ini, fin in segs:
            dados = resultado_segmento(detecciones, ini, fin)
            #debug_bordes(detecciones, ini, fin)
            resultados.append((ini, fin, dados))
            print(f"  Reposo: frames {ini}-{fin}  ({ini / fps:.2f}s a {fin / fps:.2f}s)")
            print("  " + ", ".join(f"D{d['id']}-{d['valor']}" for d in dados))
        generar_video(path, os.path.join('resultados', f'{nombre}_resultado.mp4'), resultados)