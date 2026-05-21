"""
=============================================================================
MAQUETA DE INGENIERÍA 3D — SALA DE CONFERENCIAS TRAPEZOIDAL
Análisis Geométrico Paramétrico Completo con Infraestructura Física
=============================================================================
PILARES MATEMÁTICOS:
  · Coordenadas Polares para posicionamiento de sillas en sector circular
  · Isóptica Vertical (Teorema de Tales) para cota Z de cada grada
  · Tresbolillo (desfase angular Δθ) para optimización visual inter-fila
  · Matrices de Rotación en R³ (yaw puro Rz) para orientación de sólidos
  · CSG (Composición de Sólidos) via Poly3DCollection
  · Campos Vectoriales 3D (quiver) para rutas de evacuación con gradiente Z
=============================================================================
AUTOR: Proyecto Académico — Ingeniería Paramétrica Espacial
ESTADO: Fase 7 — Infraestructura Física Completa
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 1: PRIMITIVAS GEOMÉTRICAS
# ─────────────────────────────────────────────────────────────────────────────

def crear_cubo(proporcion, posicion, angulo_rad):
    """
    Genera un paralelepípedo orientado (OBB) en R³.

    Parámetros:
      proporcion  : (l, w, h) dimensiones locales en metros
      posicion    : np.array([cx, cy, cz]) — centroide de la base inferior
      angulo_rad  : ángulo de rotación en Z (yaw), rad

    Retorna:
      Lista de 6 caras cuadriláteras [ [v0,v1,v2,v3], ... ] listas para
      Poly3DCollection.

    Álgebra:
      v_local  ∈ R^{8×3}  (vértices en marco local centrado)
      v_rot    = v_local · R_z(α)ᵀ      (rotación yaw)
      v_final  = v_rot + posicion        (traslación al marco global)
    """
    l, w, h = proporcion
    # Vértices en marco local (base centrada en origen, eje +Z hacia arriba)
    v = np.array([
        [-l/2, -w/2, 0], [ l/2, -w/2, 0], [ l/2,  w/2, 0], [-l/2,  w/2, 0],  # base inf
        [-l/2, -w/2, h], [ l/2, -w/2, h], [ l/2,  w/2, h], [-l/2,  w/2, h],  # base sup
    ])
    # Matriz de rotación yaw Rz(α)
    ca, sa = np.cos(angulo_rad), np.sin(angulo_rad)
    R = np.array([[ca, -sa, 0],
                  [sa,  ca, 0],
                  [ 0,   0, 1]])
    vf = np.dot(v, R.T) + posicion
    # 6 caras: inferior, superior, frente, atrás, izquierda, derecha
    caras = [
        [vf[0], vf[1], vf[2], vf[3]],   # base inferior
        [vf[4], vf[5], vf[6], vf[7]],   # base superior
        [vf[0], vf[1], vf[5], vf[4]],   # frente  (-w/2)
        [vf[2], vf[3], vf[7], vf[6]],   # atrás   (+w/2)
        [vf[0], vf[3], vf[7], vf[4]],   # lateral izq
        [vf[1], vf[2], vf[6], vf[5]],   # lateral der
    ]
    return caras


def crear_escenario_cilindrico(radio, altura, resolucion=40):
    """
    Genera un semicilindro sólido (escenario) mediante triangulación de abanico.

    La base y tapa se construyen como polígonos de abanico.
    La pared curva se discretiza en 'resolucion' paneles cuadriláteros.

    θ ∈ [0, π]  →  semicírculo en el semiplano Y ≥ 0
    """
    angulos = np.linspace(0, np.pi, resolucion)
    caras = []

    # Vértices de base inferior y superior
    v_inf = [[0, 0, 0]]      + [[radio*np.cos(a), radio*np.sin(a), 0]      for a in angulos]
    v_sup = [[0, 0, altura]] + [[radio*np.cos(a), radio*np.sin(a), altura]  for a in angulos]

    caras.append(v_inf)   # cara base inferior (fan)
    caras.append(v_sup)   # cara base superior (fan)

    # Paneles de la pared curva
    for i in range(1, resolucion):
        caras.append([v_inf[i], v_inf[i+1], v_sup[i+1], v_sup[i]])

    # Panel de cierre plano (diámetro)
    caras.append([v_inf[1], v_inf[-1], v_sup[-1], v_sup[1]])
    return caras


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 2: INFRAESTRUCTURA — GRADAS FÍSICAS
# ─────────────────────────────────────────────────────────────────────────────

def crear_grada_arco(r_int, r_ext, ang_min, ang_max, z_base, z_tapa, resolucion=20):
    """
    Genera la plataforma física de una fila de asientos como un sólido
    de SECTOR ANULAR EXTRUIDO (anillo de arco en planta, altura variable).

    Geometría:
      · Planta: sector anular definido por [r_int, r_ext] × [ang_min, ang_max]
      · Altura:  de z_base (cota inferior = cota de la grada anterior)
                 a z_tapa  (cota de isóptica de esta fila)

    Retorna lista de caras para Poly3DCollection.
    """
    angulos = np.linspace(ang_min, ang_max, resolucion)

    # ─ Cuatro aristas del anillo (8 curvas de vértices) ─
    arc_int_inf = np.array([[r_int*np.cos(a), r_int*np.sin(a), z_base] for a in angulos])
    arc_ext_inf = np.array([[r_ext*np.cos(a), r_ext*np.sin(a), z_base] for a in angulos])
    arc_int_sup = np.array([[r_int*np.cos(a), r_int*np.sin(a), z_tapa] for a in angulos])
    arc_ext_sup = np.array([[r_ext*np.cos(a), r_ext*np.sin(a), z_tapa] for a in angulos])

    caras = []

    # Cara superior (plataforma donde se apoyan las sillas)
    for i in range(resolucion - 1):
        caras.append([arc_int_sup[i], arc_ext_sup[i], arc_ext_sup[i+1], arc_int_sup[i+1]])

    # Cara frontal (frente de la escalera, radio interno)
    for i in range(resolucion - 1):
        caras.append([arc_int_inf[i], arc_int_inf[i+1], arc_int_sup[i+1], arc_int_sup[i]])

    # Cara trasera (radio externo)
    for i in range(resolucion - 1):
        caras.append([arc_ext_inf[i], arc_ext_inf[i+1], arc_ext_sup[i+1], arc_ext_sup[i]])

    # Cara lateral izquierda (ang_min)
    caras.append([arc_int_inf[0], arc_ext_inf[0], arc_ext_sup[0], arc_int_sup[0]])

    # Cara lateral derecha (ang_max)
    caras.append([arc_int_inf[-1], arc_ext_inf[-1], arc_ext_sup[-1], arc_int_sup[-1]])

    # Base inferior (fondo del sólido)
    for i in range(resolucion - 1):
        caras.append([arc_int_inf[i], arc_ext_inf[i], arc_ext_inf[i+1], arc_int_inf[i+1]])

    return caras


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 3: INFRAESTRUCTURA — PASILLOS / RAMPAS
# ─────────────────────────────────────────────────────────────────────────────

def crear_rampa_rectangular(x0, x1, y_arr, z_arr, ancho):
    """
    Genera un pasillo-rampa rectangular como superficie cuadrilátera
    definida por una trayectoria (y_arr, z_arr) con ancho constante en X.

    Parámetros:
      x0, x1   : límites en X del pasillo (ancho = x1 - x0)
      y_arr    : array de coordenadas Y a lo largo de la rampa
      z_arr    : array de coordenadas Z correspondientes (pendiente)
      ancho    : (no usado directamente, x0/x1 lo definen)

    Retorna lista de caras cuadriláteras.
    """
    n = len(y_arr)
    caras = []

    # Superficie superior de la rampa (la que pisan los evacuados)
    vL = np.array([[x0, y_arr[i], z_arr[i]] for i in range(n)])  # borde izquierdo
    vR = np.array([[x1, y_arr[i], z_arr[i]] for i in range(n)])  # borde derecho

    for i in range(n - 1):
        caras.append([vL[i], vR[i], vR[i+1], vL[i+1]])

    return caras


def crear_pasillo_lateral_curvo(r_pasillo, ang_pasillo, y_puerta, z_arr_y, ancho_pasillo, n=20):
    """
    Genera un pasillo lateral que sigue el arco externo de la sala
    desde la primera fila hasta la puerta de emergencia en Y = y_puerta.

    El pasillo se define como una franja de ancho `ancho_pasillo` paralela
    al radio `r_pasillo` del arco externo, con altura según isóptica.

    Retorna lista de caras.
    """
    # El pasillo lateral no sigue exactamente el arco — va en línea recta
    # diagonal desde el extremo del arco hasta la puerta.
    # Se aproxima como un paralelepípedo inclinado (rampa plana).

    # Punto de inicio: extremo del arco en la primera fila
    x_start = r_pasillo * np.cos(ang_pasillo)
    y_start = r_pasillo * np.sin(ang_pasillo)
    z_start = z_arr_y[0]

    # Punto de fin: posición de la puerta
    x_end   = x_start * 1.35   # ligeramente más al exterior
    y_end   = y_puerta
    z_end   = z_arr_y[-1]

    # Discretizar el segmento
    t = np.linspace(0, 1, n)
    xs = x_start + t * (x_end - x_start)
    ys = y_start + t * (y_end - y_start)
    zs = z_start + t * (z_end - z_start)

    # Vector perpendicular en XY para generar ancho
    dx = x_end - x_start
    dy = y_end - y_start
    norm = np.sqrt(dx**2 + dy**2)
    px, py = -dy/norm * ancho_pasillo, dx/norm * ancho_pasillo

    caras = []
    for i in range(n - 1):
        p0 = [xs[i],    ys[i],    zs[i]  ]
        p1 = [xs[i+1],  ys[i+1],  zs[i+1]]
        p2 = [xs[i+1]+px, ys[i+1]+py, zs[i+1]]
        p3 = [xs[i]+px,   ys[i]+py,   zs[i]  ]
        caras.append([p0, p1, p2, p3])

    return caras


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 4: PARÁMETROS GLOBALES DEL PROYECTO
# ─────────────────────────────────────────────────────────────────────────────

# ── Geometría del auditorio ──
NUM_FILAS        = 5
SILLAS_POR_FILA  = 6
RADIO_INICIAL    = 3.0     # m — radio de la primera fila al foco
DIST_FILAS       = 1.0     # m — separación radial entre filas

# ── Isóptica vertical (Teorema de Tales / semejanza de triángulos) ──
H_OJO = 1.10   # m — altura del ojo del espectador sentado
C     = 0.12   # m — constante de holgura visual (reducida a 0.06 en tresbolillo)
D     = 3.0    # m — distancia del foco F1 al punto de referencia de visibilidad

# ── Sector angular del auditorio ──
ANG_MIN_RAD = np.radians(62)    # límite derecho (θ mínimo)
ANG_MAX_RAD = np.radians(118)   # límite izquierdo (θ máximo)

# ── Pasillos ──
ANCHO_PASILLO_CENTRAL  = 0.90   # m
ANCHO_PASILLO_LATERAL  = 0.75   # m

# ── Escenario ──
R_ESCENARIO  = 1.20   # m
H_ESCENARIO  = 0.25   # m

# ── Sala ──
Y_PUERTAS = 8.5   # m — profundidad de las puertas de emergencia


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 5: PRE-CÁLCULO ISÓPTICO — cotas Z por fila
# ─────────────────────────────────────────────────────────────────────────────

def z_isoptica(r):
    """
    Cota Z del suelo de una fila a radio r según Isóptica Vertical:
        z(r) = max(0,  r·(H+c)/D  −  H)
    La función max evita pendientes negativas físicamente imposibles.
    """
    return max(0.0, (r * (H_OJO + C) / D) - H_OJO)

# Arrays de radios y cotas para cada fila
radios  = np.array([RADIO_INICIAL + f * DIST_FILAS for f in range(NUM_FILAS)])
z_suelo = np.array([z_isoptica(r) for r in radios])

# Cota de la base de la Fila 0 = nivel del escenario (0.0 m)
z_bases = np.concatenate([[0.0], z_suelo[:-1]])   # cada grada arranca donde termina la anterior


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 6: CONFIGURACIÓN DE LA FIGURA
# ─────────────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(16, 12))
ax  = fig.add_subplot(projection='3d')

# Fondo oscuro técnico para mejor contraste de los sólidos
fig.patch.set_facecolor('#1a1a2e')
ax.set_facecolor('#16213e')
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('#2d4a7a')
ax.yaxis.pane.set_edgecolor('#2d4a7a')
ax.zaxis.pane.set_edgecolor('#2d4a7a')
ax.tick_params(colors='#8ab4f8', labelsize=7)
ax.xaxis.label.set_color('#8ab4f8')
ax.yaxis.label.set_color('#8ab4f8')
ax.zaxis.label.set_color('#8ab4f8')


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE A: PLANTA TRAPEZOIDAL DE LA SALA
# ─────────────────────────────────────────────────────────────────────────────
#
# Trapecio isósceles:  Base menor 4.0 m (Y=0), Base mayor 11.0 m (Y=8.5)
# Área = (4+11)/2 × 8.5 = 63.75 m²  →  ratio 2.13 m²/persona
#
muros = [[[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.5, 8.5, 0.0], [-5.5, 8.5, 0.0]]]
ax.add_collection3d(Poly3DCollection(
    muros, facecolors='#0d1b3e', edgecolors='#3a6186',
    alpha=0.35, linewidths=1.5
))


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE B: ESCENARIO SEMICILÍNDRICO SÓLIDO
# ─────────────────────────────────────────────────────────────────────────────

caras_esc = crear_escenario_cilindrico(R_ESCENARIO, H_ESCENARIO)
ax.add_collection3d(Poly3DCollection(
    caras_esc, facecolors='#c0c0c0', edgecolors='#888888',
    linewidths=0.8, alpha=0.95
))


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE C: GRADAS FÍSICAS — PLATAFORMAS DE CADA FILA
# ─────────────────────────────────────────────────────────────────────────────
#
# Cada fila f genera un sólido de sector anular con:
#   r_int = radio_f - 0.5  (frente de la plataforma)
#   r_ext = radio_f + 0.5  (fondo de la plataforma)
#   z_base= cota isóptica de la fila anterior (o 0 para la primera)
#   z_tapa= cota isóptica de la fila actual
#
# Los colores degradan del gris claro (fila 0) al gris medio (fila 4)
# para visualizar la rampa escalonada.
#
colores_gradas = ['#3d5a80', '#415f82', '#456484', '#496986', '#4d6e88']

# Guardamos los extremos de cada fila para los vectores de evacuación.
# Se pre-calculan ANTES del loop de renderizado para poder dibujar las
# gradas en orden reversed sin perder los datos de posición.
puntos_pasillo_izq = []   # extremo izquierdo (θ_max)  de cada fila
puntos_pasillo_der = []   # extremo derecho  (θ_min)   de cada fila
puntos_centro_fila = []   # punto central (θ=90°) de cada fila

for f in range(NUM_FILAS):
    r_f = radios[f]
    z_t = z_suelo[f]
    puntos_pasillo_izq.append(np.array([r_f * np.cos(ANG_MAX_RAD), r_f * np.sin(ANG_MAX_RAD), z_t]))
    puntos_pasillo_der.append(np.array([r_f * np.cos(ANG_MIN_RAD), r_f * np.sin(ANG_MIN_RAD), z_t]))
    puntos_centro_fila.append(np.array([0.0, r_f, z_t]))   # θ = 90° → cos=0, sin=1

# ── CORRECCIÓN PAINTER'S ALGORITHM ──────────────────────────────────────────
# Se dibujan las gradas de ATRÁS HACIA ADELANTE (fila 4 → fila 0) para que
# el Painter's Algorithm de Matplotlib las apile correctamente: las gradas
# más lejanas al observador se pintan primero y las cercanas encima, evitando
# que tapen los objetos (sillas) que están físicamente sobre ellas.
# Adicionalmente:
#   · alpha=1.0  → desactiva el pipeline de transparencia que desordena el sort
#   · zsort='min' → ordena cada colección por su vértice más lejano en lugar
#                   del centroide, más robusto para polígonos grandes y curvos
# ─────────────────────────────────────────────────────────────────────────────
for f in reversed(range(NUM_FILAS)):          # <-- reversed: fila 4 primero
    r_f   = radios[f]
    z_t   = z_suelo[f]
    z_b   = z_bases[f]
    r_int = r_f - DIST_FILAS * 0.50
    r_ext = r_f + DIST_FILAS * 0.50

    caras_g = crear_grada_arco(
        r_int, r_ext,
        ANG_MIN_RAD, ANG_MAX_RAD,
        z_b, z_t,
        resolucion=24
    )
    col_g = Poly3DCollection(
        caras_g,
        facecolors=colores_gradas[f],
        edgecolors='#1e3a5f',
        linewidths=0.4,
        alpha=1.0               # <-- alpha=1.0: opacidad total, evita pipeline de transparencia
    )
    col_g.set_zsort('min')      # <-- zsort='min': ordena por vértice más lejano, no por centroide
    ax.add_collection3d(col_g)


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE D: PASILLO CENTRAL — RAMPA ESCALONADA EN LA BISECTRIZ θ=90°
# ─────────────────────────────────────────────────────────────────────────────
#
# La bisectriz θ=90° pasa por x=0.  El pasillo tiene ancho = ANCHO_PASILLO_CENTRAL.
# La rampa se construye como N segmentos planos que conectan cada cota de fila,
# más un tramo final continuo hasta la puerta (Y=8.5, Z≈0 por ser descenso de la
# última grade hacia salida).
#
# Discretización Y del pasillo central:
y_cp = np.array([R_ESCENARIO, *radios, Y_PUERTAS])          # Y de cada transición
z_cp = np.array([0.0,          *z_suelo, z_suelo[-1] * 0.3]) # Z correspondiente (baja al salir)

xL_cp = -ANCHO_PASILLO_CENTRAL / 2
xR_cp =  ANCHO_PASILLO_CENTRAL / 2

caras_pc = crear_rampa_rectangular(xL_cp, xR_cp, y_cp, z_cp, ANCHO_PASILLO_CENTRAL)
ax.add_collection3d(Poly3DCollection(
    caras_pc,
    facecolors='#f5c518',   # amarillo ocre — pasillo central destacado
    edgecolors='#b8860b',
    linewidths=0.6,
    alpha=0.70
))


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE E: PASILLOS LATERALES — RAMPAS DIAGONALES HACIA PUERTAS
# ─────────────────────────────────────────────────────────────────────────────
#
# Cada pasillo lateral parte del extremo angular externo (θ_max ó θ_min) de
# la última fila y converge diagonalmente hasta la puerta de emergencia.
# La cota Z sigue linealmente desde z_suelo[4] hasta ~0 (nivel de salida).
#
# ── Pasillo lateral IZQUIERDO (θ_max = 118°) ──
n_lat = 12
y_lat_izq = np.linspace(radios[0] * np.sin(ANG_MAX_RAD), Y_PUERTAS, n_lat)
z_lat_izq = np.linspace(z_suelo[0], z_suelo[-1] * 0.2,  n_lat)

caras_izq = crear_pasillo_lateral_curvo(
    r_pasillo    = radios[-1],
    ang_pasillo  = ANG_MAX_RAD,
    y_puerta     = Y_PUERTAS,
    z_arr_y      = np.linspace(z_suelo[0], z_suelo[-1] * 0.2, n_lat),
    ancho_pasillo= ANCHO_PASILLO_LATERAL
)
ax.add_collection3d(Poly3DCollection(
    caras_izq,
    facecolors='#2ecc71',
    edgecolors='#1a7a44',
    linewidths=0.5,
    alpha=0.65
))

# ── Pasillo lateral DERECHO (θ_min = 62°) ──
caras_der = crear_pasillo_lateral_curvo(
    r_pasillo    = radios[-1],
    ang_pasillo  = ANG_MIN_RAD,
    y_puerta     = Y_PUERTAS,
    z_arr_y      = np.linspace(z_suelo[0], z_suelo[-1] * 0.2, n_lat),
    ancho_pasillo= ANCHO_PASILLO_LATERAL
)
ax.add_collection3d(Poly3DCollection(
    caras_der,
    facecolors='#2ecc71',
    edgecolors='#1a7a44',
    linewidths=0.5,
    alpha=0.65
))


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE F: SILLAS — MODELO ERGONÓMICO (Asiento + Respaldo + 2 Reposabrazos)
# ─────────────────────────────────────────────────────────────────────────────

# ── CORRECCIÓN PAINTER'S ALGORITHM — SILLAS ─────────────────────────────────
# Las sillas también se renderizan de ATRÁS HACIA ADELANTE (fila 4 → fila 0).
# Esto asegura que al cambiar el ángulo de visión, las sillas de las filas
# delanteras no queden enterradas debajo de las gradas traseras en el sort.
# El alpha de los componentes se mantiene < 1 solo donde es imprescindible
# para la legibilidad visual; los sólidos principales van a 1.0.
# ─────────────────────────────────────────────────────────────────────────────
for f in reversed(range(NUM_FILAS)):          # <-- reversed: fila 4 primero
    r_f = radios[f]               # radio de la fila actual (recuperado del array pre-calculado)
    z_f = z_suelo[f]              # cota isóptica de la fila actual

    # ── Tresbolillo: desfase Δθ en filas impares ──
    delta = (ANG_MAX_RAD - ANG_MIN_RAD) / (SILLAS_POR_FILA * 2)
    if f % 2 != 0:
        angulos_silla = np.linspace(ANG_MIN_RAD + delta, ANG_MAX_RAD - delta, SILLAS_POR_FILA)
    else:
        angulos_silla = np.linspace(ANG_MIN_RAD, ANG_MAX_RAD, SILLAS_POR_FILA)

    for ang in angulos_silla:
        x  = r_f * np.cos(ang)
        y  = r_f * np.sin(ang)
        rot = ang - np.pi / 2    # yaw para orientar hacia el escenario

        # ·· Asiento (cojín) — alpha=1.0 para evitar pipeline de transparencia ··
        asiento = crear_cubo([0.45, 0.45, 0.10], [x, y, z_f], rot)
        col_asiento = Poly3DCollection(
            asiento, facecolors='#1565c0', linewidths=0.25,
            edgecolors='#0a3d62', alpha=1.0
        )
        col_asiento.set_zsort('min')
        ax.add_collection3d(col_asiento)

        # ·· Respaldo — alpha=1.0 ··
        rx = x + 0.20 * np.cos(ang)
        ry = y + 0.20 * np.sin(ang)
        respaldo = crear_cubo([0.45, 0.06, 0.50], [rx, ry, z_f + 0.10], rot)
        col_resp = Poly3DCollection(
            respaldo, facecolors='#0d47a1', linewidths=0.25,
            edgecolors='#071c4a', alpha=1.0
        )
        col_resp.set_zsort('min')
        ax.add_collection3d(col_resp)

        # ·· Reposabrazos (vector perpendicular al radio: t̂ = (sinθ, −cosθ, 0)) ··
        # t̂ × 0.24 m desplazamiento lateral
        dx = 0.24 * np.sin(ang)
        dy = -0.24 * np.cos(ang)

        r_izq = crear_cubo([0.05, 0.40, 0.22], [x + dx, y + dy, z_f + 0.10], rot)
        col_rizq = Poly3DCollection(
            r_izq, facecolors='#212121', linewidths=0.15,
            edgecolors='#000000', alpha=1.0
        )
        col_rizq.set_zsort('min')
        ax.add_collection3d(col_rizq)

        r_der = crear_cubo([0.05, 0.40, 0.22], [x - dx, y - dy, z_f + 0.10], rot)
        col_rder = Poly3DCollection(
            r_der, facecolors='#212121', linewidths=0.15,
            edgecolors='#000000', alpha=1.0
        )
        col_rder.set_zsort('min')
        ax.add_collection3d(col_rder)


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE G: PUERTAS DE EMERGENCIA
# ─────────────────────────────────────────────────────────────────────────────
#
# Dos salidas de 1.20 m de ancho, altura 2.0 m, en Y = 8.5 m
# Normativa: ≥ 0.80 m por 100 personas → 1.20 m cubre 150 personas
#
for x_puerta in [-4.5, 4.5]:
    puerta = crear_cubo([1.20, 0.10, 2.0], [x_puerta, Y_PUERTAS, 0.0], 0.0)
    ax.add_collection3d(Poly3DCollection(
        puerta, facecolors='#e74c3c', edgecolors='#8B0000',
        linewidths=1.2, alpha=0.92
    ))

# Texto de identificación de puertas
ax.text(-4.5, Y_PUERTAS + 0.3, 2.2, 'SALIDA\nEMERGENCIA', fontsize=6,
        color='#ff6b6b', ha='center', fontweight='bold')
ax.text( 4.5, Y_PUERTAS + 0.3, 2.2, 'SALIDA\nEMERGENCIA', fontsize=6,
        color='#ff6b6b', ha='center', fontweight='bold')


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE H: CAMPO VECTORIAL DE EVACUACIÓN 3D (ax.quiver)
# ─────────────────────────────────────────────────────────────────────────────
#
# ══ RUTA SECUNDARIA: Salida de fila → Pasillo (horizontal, cota exacta de la grada) ══
#
# Cada flecha nace en el extremo lateral de la fila, mantiene la cota Z
# exacta de esa fila y apunta hacia el pasillo lateral o central.
#
# Vector lateral izquierdo: apunta en −radial hacia el exterior de la sala
# Vector lateral derecho:   apunta en +radial hacia el exterior
# Vector central:           apunta ±X hacia el pasillo central (bisectriz)
#
QKW_SEC = dict(linewidths=1.8, arrow_length_ratio=0.28)

for f in range(NUM_FILAS):
    p_izq = puntos_pasillo_izq[f]   # [x, y, z] extremo izquierdo fila f
    p_der = puntos_pasillo_der[f]   # [x, y, z] extremo derecho  fila f
    p_cen = puntos_centro_fila[f]   # [x, y, z] centro θ=90° fila f

    # ── Flecha izquierda: desde extremo θ_max hacia el pasillo lateral izq ──
    # El vector apunta perpendicular al radio hacia el exterior (−sin θ_max, cos θ_max)
    # y ligeramente hacia adelante en Y (canalización hacia la salida)
    ux = -np.sin(ANG_MAX_RAD) * 0.55
    uy =  np.cos(ANG_MAX_RAD) * 0.55
    ax.quiver(p_izq[0], p_izq[1], p_izq[2],
              ux, uy, 0.0,
              color='#00e5ff', **QKW_SEC)

    # ── Flecha derecha: desde extremo θ_min hacia el pasillo lateral der ──
    ux =  np.sin(ANG_MIN_RAD) * 0.55
    uy = -np.cos(ANG_MIN_RAD) * 0.55
    # Corregimos: el vector debe apuntar hacia afuera de la sala y hacia +Y
    ux_d = -p_der[0] / np.linalg.norm(p_der[:2]) * 0.40
    uy_d =  0.50
    ax.quiver(p_der[0], p_der[1], p_der[2],
              ux_d, uy_d, 0.0,
              color='#00e5ff', **QKW_SEC)

    # ── Flechas bifurcación al pasillo central (desde ±0.5 m del centro) ──
    ax.quiver( 0.55, p_cen[1], p_cen[2],  -0.40, 0.0, 0.0,
               color='#80ffdb', linewidths=1.4, arrow_length_ratio=0.35)
    ax.quiver(-0.55, p_cen[1], p_cen[2],   0.40, 0.0, 0.0,
               color='#80ffdb', linewidths=1.4, arrow_length_ratio=0.35)


# ══ RUTA PRINCIPAL: Flujo por pasillos con gradiente Z (componente w activa) ══
#
# El gradiente en Z (componente w del quiver) demuestra matemáticamente
# cómo los evacuados ascienden a lo largo de las gradas y luego
# descienden hacia el nivel de salida (Z≈0 en Y=8.5 m).
#
QKW_PPAL = dict(linewidths=3.2, arrow_length_ratio=0.18)

# ── Pasillo Central: flujo +Y con gradiente +Z entre filas, −Z al final ──
n_seg_central = 8
y_seg_c = np.linspace(RADIO_INICIAL * 0.8, Y_PUERTAS - 0.4, n_seg_central)

for i, yc in enumerate(y_seg_c[:-1]):
    # Interpolación lineal de cota en el pasillo central
    zc   = np.interp(yc,   y_cp, z_cp)
    zc1  = np.interp(y_seg_c[i+1], y_cp, z_cp)
    dy_v = y_seg_c[i+1] - yc
    dz_v = zc1 - zc
    ax.quiver(0, yc, zc + 0.05,
              0, dy_v * 0.85, dz_v * 0.85,
              color='#ffd700', **QKW_PPAL)

# ── Pasillo Lateral IZQUIERDO: flujo diagonal con gradiente −Z hacia salida ──
# La trayectoria sigue la línea desde el extremo de la última fila hasta la puerta izq
x0_l = radios[-1] * np.cos(ANG_MAX_RAD)
y0_l = radios[-1] * np.sin(ANG_MAX_RAD)
x1_l = x0_l * 1.35
y1_l = Y_PUERTAS - 0.4
z0_l = z_suelo[-1]
z1_l = z_suelo[-1] * 0.2

n_seg_lat = 5
t_lat = np.linspace(0, 1, n_seg_lat)
xs_l = x0_l + t_lat * (x1_l - x0_l)
ys_l = y0_l + t_lat * (y1_l - y0_l)
zs_l = z0_l + t_lat * (z1_l - z0_l)

for i in range(n_seg_lat - 1):
    ax.quiver(xs_l[i], ys_l[i], zs_l[i] + 0.05,
              (xs_l[i+1]-xs_l[i])*0.85,
              (ys_l[i+1]-ys_l[i])*0.85,
              (zs_l[i+1]-zs_l[i])*0.85,
              color='#00ff88', **QKW_PPAL)

# ── Pasillo Lateral DERECHO: simétrico en X ──
x0_r = radios[-1] * np.cos(ANG_MIN_RAD)
y0_r = radios[-1] * np.sin(ANG_MIN_RAD)
x1_r = x0_r * 1.35
y1_r = Y_PUERTAS - 0.4
xs_r = x0_r + t_lat * (x1_r - x0_r)
ys_r = y0_r + t_lat * (y1_r - y0_r)
zs_r = zs_l.copy()   # cota simétrica

for i in range(n_seg_lat - 1):
    ax.quiver(xs_r[i], ys_r[i], zs_r[i] + 0.05,
              (xs_r[i+1]-xs_r[i])*0.85,
              (ys_r[i+1]-ys_r[i])*0.85,
              (zs_r[i+1]-zs_r[i])*0.85,
              color='#00ff88', **QKW_PPAL)

# ── Flechas finales de convergencia hacia marcos de puertas ──
ax.quiver( 0,    Y_PUERTAS - 0.8, z_cp[-1] + 0.05,  0,  0.6, -0.08,
           color='#ff4500', linewidths=3.5, arrow_length_ratio=0.30)
ax.quiver(-4.5,  Y_PUERTAS - 0.8, 0.10,              0,  0.6, -0.08,
           color='#ff4500', linewidths=3.5, arrow_length_ratio=0.30)
ax.quiver( 4.5,  Y_PUERTAS - 0.8, 0.10,              0,  0.6, -0.08,
           color='#ff4500', linewidths=3.5, arrow_length_ratio=0.30)


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE I: ANOTACIONES TÉCNICAS
# ─────────────────────────────────────────────────────────────────────────────

# Etiquetas de fila con cota Z
for f in range(NUM_FILAS):
    ax.text(radios[f] * np.cos(ANG_MAX_RAD) + 0.25,
            radios[f] * np.sin(ANG_MAX_RAD),
            z_suelo[f] + 0.15,
            f'F{f+1}\nZ={z_suelo[f]:.2f}m',
            fontsize=5.5, color='#e0e0e0', ha='left')

# Etiqueta del escenario
ax.text(0, 0.2, H_ESCENARIO + 0.10, 'ESCENARIO\nF(0,0,0)', fontsize=6,
        color='#ffffff', ha='center', style='italic')


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE J: LEYENDA Y CONFIGURACIÓN DE EJES
# ─────────────────────────────────────────────────────────────────────────────

leyenda = [
    mpatches.Patch(color='#3d5a80',  label='Gradas (plataformas físicas)'),
    mpatches.Patch(color='#f5c518',  label='Pasillo central (rampa)'),
    mpatches.Patch(color='#2ecc71',  label='Pasillos laterales (rampas)'),
    mpatches.Patch(color='#1565c0',  label='Asiento ergonómico'),
    mpatches.Patch(color='#e74c3c',  label='Salidas de emergencia (1.20 m)'),
    mpatches.Patch(color='#00e5ff',  label='Flujo secundario (salida de fila)'),
    mpatches.Patch(color='#ffd700',  label='Flujo principal pasillo central'),
    mpatches.Patch(color='#00ff88',  label='Flujo principal pasillos laterales'),
    mpatches.Patch(color='#ff4500',  label='Convergencia a salidas'),
]
leg = ax.legend(handles=leyenda, loc='upper left', fontsize=6.5,
                facecolor='#1a1a2e', edgecolor='#3a6186', labelcolor='#e0e0e0',
                framealpha=0.9, ncol=1)

# Escala geométrica 1:1:1 corregida (evita distorsión óptica de pendientes)
ax.set_box_aspect([12, 9, 2.5])

ax.set_xlim(-6, 6)
ax.set_ylim(0, 9)
ax.set_zlim(0, 2)

ax.set_xlabel('Eje X  [m]', labelpad=8, fontsize=8)
ax.set_ylabel('Eje Y — Profundidad  [m]', labelpad=8, fontsize=8)
ax.set_zlabel('Eje Z — Cota Isóptica  [m]', labelpad=8, fontsize=8)

ax.set_title(
    'MAQUETA DE INGENIERÍA 3D — Sala de Conferencias Trapezoidal\n'
    'Infraestructura Física: Gradas · Pasillos · Rutas Vectoriales de Evacuación en Z',
    fontsize=10, fontweight='bold', color='#e0e0e0', pad=14
)

ax.view_init(elev=24, azim=-48)

plt.tight_layout()
import os
_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sala_conferencias_3d.png')
plt.savefig(_out, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"\n  [OK] Imagen guardada en: {_out}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# REPORTE PARAMÉTRICO EN CONSOLA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  REPORTE PARAMÉTRICO — SALA DE CONFERENCIAS")
print("═"*60)
print(f"  Capacidad total        : {NUM_FILAS * SILLAS_POR_FILA} personas")
print(f"  Área trapezoidal       : {(4.0+11.0)/2 * 8.5:.2f} m²")
print(f"  Ratio habitabilidad    : {(4.0+11.0)/2 * 8.5 / (NUM_FILAS*SILLAS_POR_FILA):.2f} m²/persona")
print(f"  Radio mín / máx fila   : {radios[0]:.1f} m / {radios[-1]:.1f} m")
print(f"  Apertura angular       : {np.degrees(ANG_MIN_RAD):.0f}° → {np.degrees(ANG_MAX_RAD):.0f}°")
print()
print(f"  {'Fila':>5}  {'Radio [m]':>10}  {'Z suelo [m]':>12}  {'Z base [m]':>11}  {'Altura grada [m]':>16}")
print(f"  {'─'*5}  {'─'*10}  {'─'*12}  {'─'*11}  {'─'*16}")
for f in range(NUM_FILAS):
    alt = z_suelo[f] - z_bases[f]
    print(f"  {f+1:>5}  {radios[f]:>10.2f}  {z_suelo[f]:>12.4f}  {z_bases[f]:>11.4f}  {alt:>16.4f}")
print("═"*60)