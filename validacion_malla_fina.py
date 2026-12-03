"""
Navier-Stokes 2D estacionario (nu = 1, grad P = 0) - ENTREGA FINAL
Validacion de la reconstruccion 50x5 -> 400x40 y analisis de costo.

Se comparan dos pruebas contra una solucion resuelta directamente en la malla ORIGINAL 400x40:
  (A) Referencia del proyecto: malla original con h = 1 (como en el avance 3, 6 iteraciones de
      Newton), comparada con la reconstruccion de la solucion reducida (resuelta con h = 1).
  (B) Prueba de consistencia de la interpolacion: malla 400x40 con h = 1/8 sobre el mismo dominio
      fisico [0,50]x[0,5] de la malla reducida (reduccion fiel 8:1 del mismo problema fisico).

Ecuacion discreta (diferencias centradas, nu = 1, A = vx o vy):
    4 A_ij - (A_i+1,j + A_i-1,j + A_i,j+1 + A_i,j-1)
        + (h/2) [ vx_ij (A_i+1,j - A_i-1,j) + vy_ij (A_i,j+1 - A_i,j-1) ] = 0
Newton-Raphson: J(v_k) H_k = -F(v_k), v_k+1 = v_k + H_k, con LU dispersa (spsolve),
criterio de parada ||H||_inf < 1e-8 (igual que el avance 3).
Tiempos  : mediana de varias corridas (Newton completo incluye armar F y J), igual que en el avance 3.

Entradas : solucion_v3.csv, interpolacion_final.py (misma carpeta)
Salidas  : figuras_final/*.png (300 dpi), resultados_validacion.json

Ejecutar: python validacion_malla_fina.py [ruta_solucion_v3.csv]
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import interpolacion_final as itp

TOL, MAX_IT, V0 = 1e-8, 50, 1.0
H_GRUESA, H_ORIG, H_FINA = 1.0, 1.0, 1.0 / 8.0


# ---------------------------------------------------------------------------------------
# Modelo con paso h y Newton-Raphson con LU dispersa
# ---------------------------------------------------------------------------------------
class Modelo:
    def __init__(self, Nx, Ny, h):
        self.nx, self.ny, self.h = Nx + 1, Ny + 1, h
        self.n = self.nx * self.ny
        self.fijo = np.zeros((self.nx, self.ny), bool)
        self.vx_fij = np.zeros((self.nx, self.ny)); self.vy_fij = np.zeros((self.nx, self.ny))
        self.fijo[0, :] = True; self.vx_fij[0, :] = V0          # entrada
        self.fijo[:, 0] = True; self.fijo[:, -1] = True         # paredes
        self.vx_fij[0, 0] = self.vx_fij[0, -1] = 0.0            # esquinas de entrada
        # salida (i = Nx): nodos libres, vecino exterior = 0

    def idx(self, c, i, j):
        return c * self.n + i * self.ny + j

    def v_inicial(self):
        yn = np.linspace(-1, 1, self.ny)
        X0 = np.tile(V0 * (1 - yn ** 2), (self.nx, 1)); Y0 = np.tile(0.02 * V0 * yn, (self.nx, 1))
        X0[self.fijo] = self.vx_fij[self.fijo]; Y0[self.fijo] = self.vy_fij[self.fijo]
        return np.concatenate([X0.ravel(), Y0.ravel()])

    def F_J(self, v):
        nx, ny, n, c = self.nx, self.ny, self.n, self.h / 2
        X = v[:n].reshape(nx, ny); Y = v[n:].reshape(nx, ny)
        F = np.zeros(2 * n); R, C, D = [], [], []
        get = lambda A, i, j: A[i, j] if (0 <= i < nx and 0 <= j < ny) else 0.0
        for i in range(nx):
            for j in range(ny):
                for k in (0, 1):
                    row = self.idx(k, i, j)
                    if self.fijo[i, j]:
                        ref = self.vx_fij if k == 0 else self.vy_fij
                        F[row] = v[row] - ref[i, j]
                        R.append(row); C.append(row); D.append(1.0)
                        continue
                    A = (X, Y)[k]; ux, uy = X[i, j], Y[i, j]
                    xp, xm = get(A, i + 1, j), get(A, i - 1, j)
                    yp, ym = get(A, i, j + 1), get(A, i, j - 1)
                    F[row] = 4 * A[i, j] - (xp + xm + yp + ym) + c * ux * (xp - xm) + c * uy * (yp - ym)
                    R += [row] * 3; C += [self.idx(k, i, j), self.idx(0, i, j), self.idx(1, i, j)]
                    D += [4.0, c * (xp - xm), c * (yp - ym)]
                    for di, dj, coef in ((1, 0, -1 + c * ux), (-1, 0, -1 - c * ux),
                                         (0, 1, -1 + c * uy), (0, -1, -1 - c * uy)):
                        if 0 <= i + di < nx and 0 <= j + dj < ny:
                            R.append(row); C.append(self.idx(k, i + di, j + dj)); D.append(coef)
        return F, sp.coo_matrix((D, (R, C)), shape=(2 * n, 2 * n)).tocsc()


def newton(m):
    """Devuelve (v, errores[(k, ||F(v_{k-1})||inf, ||H_k||inf)], segundos)."""
    t0 = time.perf_counter()
    v = m.v_inicial(); errores = []
    for k in range(1, MAX_IT + 1):
        F, J = m.F_J(v)
        Hk = spla.spsolve(J, -F)
        v = v + Hk
        errores.append((k, float(np.max(np.abs(F))), float(np.max(np.abs(Hk)))))
        if errores[-1][2] < TOL:
            break
    return v, errores, time.perf_counter() - t0


def newton_mediana(m, corridas):
    """Newton completo repetido; devuelve (v, errores, mediana_de_tiempos) como en el avance 3."""
    tiempos = []
    for _ in range(corridas):
        v, errores, t = newton(m)
        tiempos.append(t)
    return v, errores, float(np.median(tiempos))


# ---------------------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------------------
def fig_newton(errores, archivo):
    k = [e[0] for e in errores]
    fig, ax = plt.subplots(figsize=(5.6, 3.3), constrained_layout=True)
    ax.semilogy(k, [e[1] for e in errores], "o-", label=r"$\|F(v^{(k-1)})\|_\infty$")
    ax.semilogy(k, [e[2] for e in errores], "s-", label=r"$\|H^{(k)}\|_\infty$")
    ax.axhline(TOL, color="gray", ls="--", lw=1, label="tolerancia $10^{-8}$")
    ax.set_xlabel("Iteración $k$ de Newton–Raphson"); ax.set_ylabel("Error (norma infinito)")
    ax.set_xticks(k); ax.grid(alpha=0.3, which="major"); ax.legend()
    fig.savefig(os.path.join(itp.SALIDA, archivo), bbox_inches="tight"); plt.close(fig)


def fig_validacion_zoom(coords, Vc, Vi, Vd, archivo, xmax, ymax, t_c, t_d, etq_x, etq_y):
    """Zona de entrada: (a) reducida, (b) reconstruida, (c) solucion directa, (d) error absoluto."""
    xc, yc, xf, yf = coords
    E = np.abs(Vi - Vd)
    fig, axs = plt.subplots(4, 1, figsize=(7.4, 10.2), constrained_layout=True)
    datos = [(axs[0], xc, yc, Vc, "nearest", t_c),
             (axs[1], xf, yf, Vi, "gouraud", "(b) Reconstrucción $400\\times40$: spline cúbico natural 2D"),
             (axs[2], xf, yf, Vd, "gouraud", t_d)]
    for k, (ax, xs, ys, Z, sh, tit) in enumerate(datos):
        pm = ax.pcolormesh(xs, ys, Z.T, shading=sh, cmap="inferno", vmin=0, vmax=V0, rasterized=True)
        if k > 0:
            ax.contour(xf, yf, Z.T, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="white", linewidths=0.5, alpha=0.9)
        ax.set_title(tit, loc="left"); itp._formato_ejes(ax, xmax, ultimo=False, ymax=ymax, etq_y=etq_y)
    cb = fig.colorbar(pm, ax=axs[:3], location="right", shrink=0.9, pad=0.02, aspect=28); cb.set_label("$v_x$")
    pe = axs[3].pcolormesh(xf, yf, E.T, shading="gouraud", cmap="magma", rasterized=True)
    axs[3].set_title("(d) Error absoluto $|v_x^{\\mathrm{interp}} - v_x^{\\mathrm{directo}}|$", loc="left")
    itp._formato_ejes(axs[3], xmax, ultimo=True, ymax=ymax, etq_x=etq_x, etq_y=etq_y)
    cbe = fig.colorbar(pe, ax=axs[3], location="right", shrink=0.9, pad=0.02, aspect=10); cbe.set_label("error")
    fig.savefig(os.path.join(itp.SALIDA, archivo), bbox_inches="tight"); plt.close(fig)


def fig_error_vs_x(xf, E, xlim, archivo, etq_x):
    fig, ax = plt.subplots(figsize=(6.6, 3.4), constrained_layout=True)
    ax.semilogy(xf, np.maximum(E.max(axis=1), 1e-12), label="máximo sobre $y$")
    ax.semilogy(xf, np.maximum(E.mean(axis=1), 1e-12), label="media sobre $y$")
    ax.set_xlim(0, xlim); ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel(etq_x); ax.set_ylabel("Error absoluto de $v_x$")
    ax.set_title("Error de la reconstrucción por columna de la malla original", loc="left")
    ax.grid(alpha=0.3, which="major"); ax.legend()
    fig.savefig(os.path.join(itp.SALIDA, archivo), bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------------------
def metricas(V, Vd, xf, umbrales):
    E = np.abs(V - Vd)
    d = dict(max=float(E.max()), media=float(E.mean()), L2rel=float(np.linalg.norm(V - Vd) / np.linalg.norm(Vd)))
    for xm in umbrales:
        d[f"max_x>={xm:g}"] = float(E[xf >= xm].max()); d[f"media_x>={xm:g}"] = float(E[xf >= xm].mean())
    return d


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(itp.AQUI, "solucion_v3.csv")
    os.makedirs(itp.SALIDA, exist_ok=True); itp.estilo_figuras()
    res = {}
    K, vxc, vyc = itp.leer_solucion(ruta)
    xc, yc, xf, yf = itp.mallas()                       # coordenadas = indices de la malla original

    # 1. Malla reducida (h = 1): control contra solucion_v3.csv y tiempo
    mg = Modelo(itp.NX_C, itp.NY_C, H_GRUESA)
    vg, err_g, t_g = newton_mediana(mg, 7)
    ctl = float(np.abs(vg[:mg.n].reshape(mg.nx, mg.ny) - vxc).max())
    Fg, Jg = mg.F_J(mg.v_inicial())
    print(f"[reducida 50x5, h = 1 ] Newton: {len(err_g)} it., {t_g:.3f} s | 2N = {2*mg.n}, nnz(J) = {Jg.nnz} "
          f"| max|vx - csv| = {ctl:.1e}")
    fig_newton(err_g, "newton_convergencia.png")

    # 2. (A) Malla original 400x40 con h = 1 (referencia del proyecto, avance 3)
    mo = Modelo(itp.NX_F, itp.NY_F, H_ORIG)
    vo, err_o, t_o = newton_mediana(mo, 3)
    Fo, Jo = mo.F_J(mo.v_inicial())
    VXo = vo[:mo.n].reshape(mo.nx, mo.ny)
    print(f"[original 400x40, h = 1] Newton: {len(err_o)} it., {t_o:.3f} s | 2N = {2*mo.n}, nnz(J) = {Jo.nnz} "
          f"| ||H||inf final = {err_o[-1][2]:.1e}")

    # 3. Reconstruccion por interpolacion (tiempo medido)
    tiempos_i = []
    for _ in range(20):
        t0 = time.perf_counter()
        vx_raw, vx_fin = itp.reconstruir_campo(vxc, V0, acotar=True)
        tiempos_i.append(time.perf_counter() - t0)
    t_i = float(np.median(tiempos_i))
    vx_lim = np.clip(vx_raw, vxc.min(), vxc.max())
    print(f"[interpolacion        ] spline natural 2D (vx): {t_i*1e3:.2f} ms")

    # 4. (A) errores frente a la original h = 1
    umb = (8, 24, 40, 100)
    res["A_etapas"] = {"spline_crudo": metricas(vx_raw, VXo, xf, umb), "con_limitador": metricas(vx_lim, VXo, xf, umb),
                       "final": metricas(vx_fin, VXo, xf, umb)}
    for nom, d in res["A_etapas"].items():
        print(f"[A error vx] {nom:14s}: max = {d['max']:.3e} | media = {d['media']:.3e} | L2 rel = {d['L2rel']:.3e}")
    for xm in umb:
        d = res["A_etapas"]["final"]
        print(f"[A error vx] final, x >= {xm:3d}: max = {d[f'max_x>={xm:g}']:.3e} | media = {d[f'media_x>={xm:g}']:.3e}")
    EA = np.abs(vx_fin - VXo)
    i, j = np.unravel_index(np.argmax(EA), EA.shape)
    res["A_argmax"] = dict(x=float(xf[i]), y=float(yf[j]), interp=float(vx_fin[i, j]), directo=float(VXo[i, j]))
    print(f"[A error vx] maximo en (x = {xf[i]:.0f}, y = {yf[j]:.0f}): interp = {vx_fin[i, j]:.3f}, original = {VXo[i, j]:.3f}")
    res["A_nodos_comunes"] = float(np.abs(VXo[::8, ::8] - vxc).max())
    print(f"[A nodos comunes     ] max|vx_original - vx_reducida| = {res['A_nodos_comunes']:.3e}")
    res["A_fila_y16"] = []
    for ie in (8, 16, 40, 100, 200):
        res["A_fila_y16"].append(dict(x=ie, reducida=float(vxc[ie // 8, 2]) if ie % 8 == 0 else None,
                                      interp=float(vx_fin[ie, 16]), original=float(VXo[ie, 16])))
        print(f"[A y = 16] x = {ie:3d}: reducida {vxc[ie//8, 2]:.4f} | interp {vx_fin[ie, 16]:.4f} | original {VXo[ie, 16]:.4f}")
    # decaimiento de la original (longitud e-fold en la fila central)
    v = VXo[:, 20]; i1 = int(np.argmax(v < 0.5)); 
    res["A_original_x_mitad"] = int(i1)
    print(f"[A original] vx(y=20) cae por debajo de 0.5 en x = {i1}; vx(100) = {VXo[100,20]:.4f}, vx(200) = {VXo[200,20]:.2e}")
    fig_validacion_zoom((xc, yc, xf, yf), vxc, vx_fin, VXo, "validacion_original_zoom.png", itp.X_ZOOM, itp.H,
                        "(a) Malla reducida $50\\times5$ (Newton–Raphson, $h=1$)",
                        "(c) Solución directa en la malla original $400\\times40$ (Newton–Raphson, $h=1$)",
                        "$x$ (índice de nodo de la malla original)", "$y$ (nodo)")
    fig_error_vs_x(xf, EA, 200, "error_vs_x_original.png", "$x$ (índice de nodo)")

    # 5. (B) prueba de consistencia: 400x40 con h = 1/8 sobre el dominio fisico [0,50]x[0,5]
    mf = Modelo(itp.NX_F, itp.NY_F, H_FINA)
    vf, err_f, t_f = newton_mediana(mf, 3)
    VXd = vf[:mf.n].reshape(mf.nx, mf.ny)
    print(f"[consistencia 400x40, h = 1/8] Newton: {len(err_f)} it., {t_f:.3f} s | ||H||inf final = {err_f[-1][2]:.1e}")
    umbB = (0.5, 1.0, 2.0, 5.0)
    xcB, ycB, xfB, yfB = itp.mallas(50.0, 5.0)
    res["B_etapas"] = {"spline_crudo": metricas(vx_raw, VXd, xfB, umbB), "con_limitador": metricas(vx_lim, VXd, xfB, umbB),
                       "final": metricas(vx_fin, VXd, xfB, umbB)}
    for nom, d in res["B_etapas"].items():
        print(f"[B error vx] {nom:14s}: max = {d['max']:.3e} | media = {d['media']:.3e} | L2 rel = {d['L2rel']:.3e}")
    for xm in umbB:
        d = res["B_etapas"]["final"]
        print(f"[B error vx] final, x >= {xm:3.1f}: max = {d[f'max_x>={xm:g}']:.3e} | media = {d[f'media_x>={xm:g}']:.3e}")
    EB = np.abs(vx_fin - VXd)
    i, j = np.unravel_index(np.argmax(EB), EB.shape)
    res["B_argmax"] = dict(x=float(xfB[i]), y=float(yfB[j]), interp=float(vx_fin[i, j]), directo=float(VXd[i, j]))
    res["B_nodos_comunes"] = float(np.abs(VXd[::8, ::8] - vxc).max())
    print(f"[B nodos comunes     ] max|vx_fina - vx_reducida| = {res['B_nodos_comunes']:.3e}")
    fig_validacion_zoom((xcB, ycB, xfB, yfB), vxc, vx_fin, VXd, "consistencia_h18_zoom.png", 12.0, 5.0,
                        "(a) Malla reducida $50\\times5$ (Newton–Raphson, $h=1$)",
                        "(c) Solución directa $400\\times40$ (Newton–Raphson, $h=1/8$)",
                        "$x$ (dominio físico de la malla reducida)", "$y$")

    # 6. Reduccion con h = 8 (reduccion fiel del problema original): esquema centrado inestable
    m8 = Modelo(itp.NX_C, itp.NY_C, 8.0)
    _, err8, _ = newton(m8)
    res["h8"] = dict(iteraciones=len(err8), convergio=bool(err8[-1][2] < TOL), H_final=err8[-1][2], Re_h=8.0)
    print(f"[reducida con h = 8   ] Re_h = 8: Newton {len(err8)} it., converge = {res['h8']['convergio']} (||H||inf final = {err8[-1][2]:.1e})")

    # 7. Costo
    res["costo"] = dict(
        gruesa=dict(dim=2 * mg.n, nnz=int(Jg.nnz), it=len(err_g), t_newton=t_g),
        original=dict(dim=2 * mo.n, nnz=int(Jo.nnz), it=len(err_o), t_newton=t_o,
                      mem_densa_GB=(2 * mo.n) ** 2 * 8 / 1e9,
                      mem_CSR_MB=(Jo.data.nbytes + Jo.indices.nbytes + Jo.indptr.nbytes) / 1e6),
        t_interp=t_i, razon_dim=(2 * mo.n) / (2 * mg.n), razon_t=t_o / (t_g + t_i))
    c = res["costo"]
    print(f"[costo] dim 2N: {c['gruesa']['dim']} -> {c['original']['dim']} (x{c['razon_dim']:.0f}) | Newton: {t_g:.3f} s -> {t_o:.2f} s "
          f"(x{c['razon_t']:.0f} incluyendo la interpolacion) | interpolacion {t_i*1e3:.2f} ms")
    res["newton_gruesa"] = err_g; res["newton_original"] = err_o; res["newton_fina_h18"] = err_f
    json.dump(res, open(os.path.join(itp.AQUI, "resultados_validacion.json"), "w"), indent=1)
    print(f"\nListo: {itp.SALIDA}/ y resultados_validacion.json")


if __name__ == "__main__":
    main()
