"""
Navier-Stokes 2D estacionario (nu = 1, h = 1, grad P = 0) - ENTREGA FINAL
Reconstruccion de la malla ORIGINAL 400x40 a partir de la solucion de la malla reducida 50x5
mediante interpolacion 2D con spline cubico natural, y mapas de calor.

Mallas (coordenadas = indices de nodo de la malla original, paso 1):
  malla original : 401 x 41 nodos (400x40 celdas), x en [0, 400], y en [0, 40]
  malla reducida :  51 x  6 nodos ( 50x5  celdas), nodos en x = 8 i, y = 8 j (reduccion 8:1)

Metodo (reconstruir_campo):
  1. Spline cubico natural (S'' = 0 en los extremos) en x para cada fila de datos y luego
     en y para cada columna: spline bicubico tensorial natural. Como el spline es lineal
     en los datos, el orden de las dos pasadas no cambia el resultado, y como es invariante
     a escala, solo importa que los nodos reducidos esten en los indices 8i, 8j.
     Se usa scipy.interpolate.CubicSpline(bc_type='natural') porque RectBivariateSpline
     (FITPACK) no permite imponer la condicion natural y RegularGridInterpolator con
     method='cubic' tampoco la expone.
  2. Limitador de cota: el valor interpolado se recorta a [min, max] de los datos reducidos
     (el spline global oscila cerca de la discontinuidad de la entrada).
  3. Condiciones de frontera: en la malla original se imponen los valores de frontera, que
     son exactos (entrada vx = v0, paredes v = 0).

Entrada : solucion_v3.csv (columnas iteracion,i,j,vx,vy; se usa la ultima iteracion de Newton)
Salidas : figuras_final/*.png (dpi = 300), interpolado_400x40.csv, resultados_interpolacion.json

Ejecutar: python interpolacion_final.py [ruta_solucion_v3.csv]
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.interpolate import CubicSpline

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, "figuras_final")
NX_C, NY_C = 50, 5          # celdas de la malla reducida
NX_F, NY_F = 400, 40        # celdas de la malla original
L, H = 400.0, 40.0          # dominio de la malla original (paso 1)
V0 = 1.0                    # velocidad de entrada
DPI = 300
X_ZOOM = 100.0              # zona de entrada que se amplia en los mapas de detalle


def sci(x):
    """Formato LaTeX con coma decimal: 2.3e-29 -> 2{,}3\\times10^{-29}."""
    m, e = f"{x:.1e}".split("e")
    return f"{m.replace('.', '{,}')}\\times10^{{{int(e)}}}"


def estilo_figuras():
    """Estilo comun de todas las figuras (serif, matematicas tipo Computer Modern)."""
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": DPI, "axes.linewidth": 0.7,
    })


def mallas(Lx=None, Hy=None):
    """Nodos de la malla reducida (xc, yc) y de la original (xf, yf) sobre [0,Lx]x[0,Hy]."""
    Lx = L if Lx is None else Lx
    Hy = H if Hy is None else Hy
    return (np.linspace(0.0, Lx, NX_C + 1), np.linspace(0.0, Hy, NY_C + 1),
            np.linspace(0.0, Lx, NX_F + 1), np.linspace(0.0, Hy, NY_F + 1))


# ---------------------------------------------------------------------------------------
# Lectura e interpolacion
# ---------------------------------------------------------------------------------------
def leer_solucion(ruta):
    """Devuelve (k_final, vx, vy) de la ultima iteracion de Newton; matrices [i, j]."""
    with open(ruta, newline="") as f:
        filas = list(csv.DictReader(f))
    K = max(int(r["iteracion"]) for r in filas)
    vx = np.zeros((NX_C + 1, NY_C + 1)); vy = np.zeros_like(vx)
    for r in filas:
        if int(r["iteracion"]) == K:
            vx[int(r["i"]), int(r["j"])] = float(r["vx"])
            vy[int(r["i"]), int(r["j"])] = float(r["vy"])
    return K, vx, vy


def spline_natural_2d(Z, xnodos, ynodos, xdest, ydest):
    """Spline cubico natural tensorial: Z[i, j] en (xnodos[i], ynodos[j]) -> malla destino."""
    A = CubicSpline(xnodos, Z, axis=0, bc_type="natural")(xdest)      # pasada en x
    return CubicSpline(ynodos, A, axis=1, bc_type="natural")(ydest)   # pasada en y


def imponer_fronteras(Z, entrada):
    """Impone en la malla original los valores de frontera exactos.
    entrada = v0 para vx (columna de entrada), 0 para vy; paredes = 0; esquinas de entrada = 0."""
    Z = Z.copy()
    Z[0, :] = entrada
    Z[0, 0] = Z[0, -1] = 0.0
    Z[:, 0] = 0.0; Z[:, -1] = 0.0
    return Z


def reconstruir_campo(Zc, entrada, acotar):
    """Devuelve (spline_crudo, campo_final). campo_final = spline + limitador + fronteras."""
    xc, yc, xf, yf = mallas()
    crudo = spline_natural_2d(Zc, xc, yc, xf, yf)
    final = np.clip(crudo, Zc.min(), Zc.max()) if acotar else crudo.copy()
    return crudo, imponer_fronteras(final, entrada)


