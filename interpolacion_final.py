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


def verificar(nombre, Zc, crudo, final):
    """Propiedades del spline y del post-proceso. Devuelve un diccionario."""
    xc, yc, xf, yf = mallas()
    ix = np.rint(xc / (L / NX_F)).astype(int); iy = np.rint(yc / (H / NY_F)).astype(int)
    err_nodos = float(np.max(np.abs(final[np.ix_(ix, iy)] - Zc)))
    s2x = float(np.max(np.abs(CubicSpline(xc, Zc, axis=0, bc_type="natural")(xc[[0, -1]], 2))))
    s2y = float(np.max(np.abs(CubicSpline(yc, Zc, axis=1, bc_type="natural")(yc[[0, -1]], 2))))
    exceso = np.maximum(crudo - Zc.max(), Zc.min() - crudo)
    fuera = int(np.sum(exceso > 1e-12))
    i, j = np.unravel_index(np.argmax(exceso), exceso.shape)
    res = dict(err_nodos=err_nodos, S2_x=s2x, S2_y=s2y, nodos_fuera=fuera, total=int(crudo.size),
               exceso_max=float(exceso.max()), exceso_x=float(xf[i]), exceso_y=float(yf[j]),
               rango_gruesa=[float(Zc.min()), float(Zc.max())],
               rango_fina=[float(final.min()), float(final.max())])
    print(f"[{nombre}] |S(nodo) - dato|max = {err_nodos:.2e} | |S''| en extremos: x {s2x:.1e}, y {s2y:.1e}")
    print(f"[{nombre}] spline crudo fuera del rango de los datos: {fuera} de {crudo.size} nodos, "
          f"exceso max = {exceso.max():.3e} en (x = {xf[i]:.0f}, y = {yf[j]:.1f})")
    return res


# ---------------------------------------------------------------------------------------
# Mapas de calor
# ---------------------------------------------------------------------------------------
def _formato_ejes(ax, xmax, ultimo, ymax=None, etq_x="$x$", etq_y="$y$"):
    ymax = H if ymax is None else ymax
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.set_aspect("equal")
    paso_x = 50 if xmax >= 300 else 10 if xmax >= 80 else 5 if xmax >= 30 else 1
    paso_y = 10 if ymax >= 20 else 1
    ax.xaxis.set_major_locator(MultipleLocator(paso_x)); ax.yaxis.set_major_locator(MultipleLocator(paso_y))
    ax.set_ylabel(etq_y)
    if ultimo:
        ax.set_xlabel(etq_x)
    else:
        ax.tick_params(labelbottom=False)


def mapa_dos_mallas(Zc, Zf, etiqueta, cmap, vmin, vmax, archivo, xmax=L, niveles=None,
                    nodos=False, nota=None, titulo=None):
    """Panel superior: malla reducida (celdas en bloques, 'nearest'). Panel inferior: malla
    original reconstruida (suave). Misma escala de color y relacion de aspecto real (x:y)."""
    xc, yc, xf, yf = mallas()
    alto_fig = 3.1 if xmax > 200 else 5.7      # dominio completo (10:1) o zona ampliada (2.5:1)
    fig, axs = plt.subplots(2, 1, figsize=(9.2, alto_fig), constrained_layout=True)
    paneles = [(axs[0], xc, yc, Zc, "nearest",
                "(a) Malla reducida $50\\times5$ (51$\\times$6 nodos): solución de Newton–Raphson"),
               (axs[1], xf, yf, Zf, "gouraud",
                "(b) Malla original $400\\times40$ (401$\\times$41 nodos): spline cúbico natural 2D")]
    for k, (ax, xs, ys, Z, sh, tit) in enumerate(paneles):
        pm = ax.pcolormesh(xs, ys, Z.T, shading=sh, cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
        if niveles is not None and k == 1:
            cs = ax.contour(xf, yf, Z.T, levels=niveles, colors="white", linewidths=0.55, alpha=0.9)
            ax.clabel(cs, fmt="%.1f", fontsize=6, inline=True, inline_spacing=2)
        if nodos and k == 1:
            XC, YC = np.meshgrid(xc, yc, indexing="ij")
            ax.scatter(XC, YC, s=7, c="white", edgecolors="black", linewidths=0.4, zorder=3)
        ax.set_title(tit, loc="left")
        _formato_ejes(ax, xmax, ultimo=(k == 1), etq_x="$x$ (índice de nodo de la malla original)",
                      etq_y="$y$ (nodo)")
    cb = fig.colorbar(pm, ax=axs, location="right", shrink=0.92, pad=0.015, aspect=22)
    cb.set_label(etiqueta); cb.ax.tick_params(labelsize=8)
    if nota:
        axs[1].text(0.5, 0.5, nota, transform=axs[1].transAxes, ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.4", alpha=0.95))
    if titulo:
        fig.suptitle(titulo, fontsize=11)
    fig.savefig(os.path.join(SALIDA, archivo), bbox_inches="tight")
    plt.close(fig)


def figura_perfiles(vx_c, vx_f, archivo):
    """(a) Decaimiento longitudinal en la fila j = 2 de la reducida (escala log).
    (b) Perfiles transversales de vx en los nodos reducidos i = 1, 2, 3, 5."""
    xc, yc, xf, yf = mallas()
    j_c = 2; j_f = 8 * j_c
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.3), constrained_layout=True)
    ax = axs[0]
    ax.semilogy(xf, np.maximum(vx_f[:, j_f], 1e-12), color="tab:blue", lw=1.5, label="spline natural (malla original)")
    ax.semilogy(xc, np.maximum(vx_c[:, j_c], 1e-12), "o", ms=3.5, color="black", label="nodos de la malla reducida")
    ax.set_xlim(0, 200); ax.set_ylim(1e-6, 2)
    ax.set_xlabel("$x$ (índice de nodo)"); ax.set_ylabel(f"$v_x(x,\\,y={int(yf[j_f])})$")
    ax.set_title(f"(a) Decaimiento longitudinal en $y={int(yf[j_f])}$", loc="left")
    ax.grid(alpha=0.3, which="major"); ax.legend(loc="upper right")
    ax = axs[1]
    colores = plt.cm.viridis(np.linspace(0.05, 0.85, 4))
    for col, i_c in zip(colores, (1, 2, 3, 5)):
        i_f = 8 * i_c
        ax.plot(vx_f[i_f, :], yf, color=col, lw=1.5, label=f"$x={int(xc[i_c])}$")
        ax.plot(vx_c[i_c, :], yc, "o", ms=3.5, color=col, mec="black", mew=0.4)
    ax.set_xlabel("$v_x$"); ax.set_ylabel("$y$ (nodo)"); ax.set_ylim(0, H)
    ax.set_title("(b) Perfiles transversales (puntos: nodos reducidos)", loc="left")
    ax.grid(alpha=0.3); ax.legend(loc="upper right")
    fig.savefig(os.path.join(SALIDA, archivo), bbox_inches="tight")
    plt.close(fig)


def exportar_csv(ruta, vx_f, vy_f):
    xc, yc, xf, yf = mallas()
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["i", "j", "vx", "vy"])
        for i in range(vx_f.shape[0]):
            for j in range(vx_f.shape[1]):
                w.writerow([i, j, f"{vx_f[i, j]:.10e}", f"{vy_f[i, j]:.10e}"])


# ---------------------------------------------------------------------------------------
def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "solucion_v3.csv")
    os.makedirs(SALIDA, exist_ok=True)
    estilo_figuras()
    K, vx_c, vy_c = leer_solucion(ruta)
    xc, yc, xf, yf = mallas()
    print(f"Iteracion final de Newton: k = {K} | malla reducida {len(xc)}x{len(yc)} -> malla original {len(xf)}x{len(yf)}\n")

    vx_raw, vx_f = reconstruir_campo(vx_c, V0, acotar=True)
    vy_raw, vy_f = reconstruir_campo(vy_c, 0.0, acotar=False)
    res = {"k_newton": K, "vx": verificar("vx", vx_c, vx_raw, vx_f), "vy": verificar("vy", vy_c, vy_raw, vy_f)}
    res["max_abs_vy_gruesa"] = float(np.abs(vy_c).max()); res["max_abs_vy_fina"] = float(np.abs(vy_f).max())
    print(f"max|vy| reducida = {res['max_abs_vy_gruesa']:.2e} | original reconstruida = {res['max_abs_vy_fina']:.2e} (cero por simetria)")

    niv = [0.1, 0.3, 0.5, 0.7, 0.9]
    mapa_dos_mallas(vx_c, vx_f, "$v_x$", "inferno", 0.0, V0, "mapa_vx_gruesa_vs_fina.png", niveles=niv,
                    titulo="Campo de velocidad horizontal $v_x$: malla reducida $50\\times5$ y reconstrucción en la malla original $400\\times40$")
    mapa_dos_mallas(vx_c, vx_f, "$v_x$", "inferno", 0.0, V0, "mapa_vx_zoom_entrada.png", xmax=X_ZOOM,
                    niveles=niv, nodos=True,
                    titulo=f"Campo $v_x$: zona de entrada $0\\leq x\\leq {X_ZOOM:.0f}$ (puntos: nodos de la malla reducida)")
    lim = 0.012   # escala de vy en la iteracion inicial de Newton (|vy| <= 0.012)
    mapa_dos_mallas(vy_c, vy_f, "$v_y$", "coolwarm", -lim, lim, "mapa_vy_gruesa_vs_fina.png",
                    nota=f"$v_y\\approx 0$ (máx $|v_y| = {sci(res['max_abs_vy_fina'])}$), por la simetría del dominio",
                    titulo="Campo de velocidad vertical $v_y$ (escala fija $\\pm0{,}012$, la de la iteración inicial)")
    figura_perfiles(vx_c, vx_f, "perfiles_vx.png")

    exportar_csv(os.path.join(AQUI, "interpolado_400x40.csv"), vx_f, vy_f)
    json.dump(res, open(os.path.join(AQUI, "resultados_interpolacion.json"), "w"), indent=1)
    print(f"\nListo: {SALIDA}/ (PNG a {DPI} dpi), interpolado_400x40.csv, resultados_interpolacion.json")


if __name__ == "__main__":
    main()
