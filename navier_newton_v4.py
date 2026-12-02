"""
Navier-Stokes 2D estacionario (nu = 1, h = 1, grad P = 0) - TERCER AVANCE (v4)
Newton-Raphson donde el paso se obtiene RESOLVIENDO el sistema lineal
        J(v_k) H_k = -F(v_k),      v_{k+1} = v_k + H_k
en lugar de formar la inversa explicita de J (segundo avance).

Contenido:
  1. Verificacion del Jacobiano (diferencias finitas) y de la inversa.
  2. Newton con inversa explicita vs Newton con sistema lineal (misma malla 50x5).
  3. Analisis de costo computacional (tiempo y memoria) al aumentar la malla.
  4. Factibilidad de Gradiente Descendiente y Gradiente Conjugado para J H = -F.
  5. Richardson, Jacobi y Gauss-Seidel para J H = -F; comparacion de criterios de parada
     (externos de Newton e internos del sistema lineal) y conteo de operaciones.

Genera: figuras en fig3/, resultados en resultados3.json y solucion_v3.csv
En todos los resolutores iterativos el sistema lineal de CADA iteracion de Newton arranca
desde el mismo valor inicial H = 0.
Ejecutar:  python navier_newton_v3.py
"""
import os, csv, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("fig3", exist_ok=True)
TOL, MAX_IT = 1e-8, 50
V0 = 1.0


# =====================================================================
#  Modelo: F(v) = 0 y Jacobiano J(v)  (identico al segundo avance)
# =====================================================================
class Modelo:
    def __init__(self, Nx, Ny, v0=V0):
        self.Nx, self.Ny, self.v0 = Nx, Ny, v0
        self.nx, self.ny = Nx + 1, Ny + 1
        self.n = self.nx * self.ny               # nodos
        self.fijo = np.zeros((self.nx, self.ny), dtype=bool)
        self.val_vx = np.zeros((self.nx, self.ny))
        self.val_vy = np.zeros((self.nx, self.ny))
        self.fijo[0, :] = True; self.val_vx[0, :] = v0       # entrada
        self.fijo[:, 0] = True; self.fijo[:, -1] = True      # paredes
        self.val_vx[0, 0] = self.val_vx[0, -1] = 0.0         # esquinas de entrada
        # salida i = Nx: nodos libres, vecino exterior = 0 (caso 5)

    def col(self, c, i, j):
        """Indice de la incognita: c = 0 -> vx, c = 1 -> vy."""
        return c * self.n + i * self.ny + j

    def v_inicial(self):
        """Matrices iniciales Vx (parabolica) y Vy (pequena) cerca de la solucion."""
        yn = np.linspace(-1, 1, self.ny)
        X0 = np.tile(self.v0 * (1 - yn ** 2), (self.nx, 1))
        Y0 = np.tile(0.02 * self.v0 * yn, (self.nx, 1))
        X0[self.fijo] = self.val_vx[self.fijo]
        Y0[self.fijo] = self.val_vy[self.fijo]
        return np.concatenate([X0.ravel(), Y0.ravel()])

    def F_J(self, v):
        """Devuelve F(v) y J(v) (J en formato disperso CSR)."""
        nx, ny, n = self.nx, self.ny, self.n
        X = v[:n].reshape(nx, ny); Y = v[n:].reshape(nx, ny)
        campos = (X, Y)
        F = np.zeros(2 * n)
        r, c_, d = [], [], []
        get = lambda A, i, j: A[i, j] if (0 <= i < nx and 0 <= j < ny) else 0.0
        for i in range(nx):
            for j in range(ny):
                for c in (0, 1):
                    row = self.col(c, i, j)
                    if self.fijo[i, j]:
                        F[row] = v[row] - (self.val_vx if c == 0 else self.val_vy)[i, j]
                        r.append(row); c_.append(row); d.append(1.0)
                        continue
                    A = campos[c]
                    ux, uy = X[i, j], Y[i, j]
                    xp, xm = get(A, i + 1, j), get(A, i - 1, j)
                    yp, ym = get(A, i, j + 1), get(A, i, j - 1)
                    F[row] = (4 * A[i, j] - (xp + xm + yp + ym)
                              + 0.5 * ux * (xp - xm) + 0.5 * uy * (yp - ym))
                    r += [row, row, row]
                    c_ += [self.col(c, i, j), self.col(0, i, j), self.col(1, i, j)]
                    d += [4.0, 0.5 * (xp - xm), 0.5 * (yp - ym)]   # se suman duplicados
                    for di, dj, k in ((1, 0, -1 + 0.5 * ux), (-1, 0, -1 - 0.5 * ux),
                                      (0, 1, -1 + 0.5 * uy), (0, -1, -1 - 0.5 * uy)):
                        if 0 <= i + di < nx and 0 <= j + dj < ny:
                            r.append(row); c_.append(self.col(c, i + di, j + dj)); d.append(k)
        J = sp.coo_matrix((d, (r, c_)), shape=(2 * n, 2 * n)).tocsr()
        return F, J


# =====================================================================
#  Resolutores del sistema lineal J H = b
# =====================================================================
def paso_inversa(J, F):
    """Segundo avance: H = -J^{-1} F con la inversa explicita."""
    return -np.linalg.inv(J) @ F

def paso_solve(J, F):
    """Tercer avance: se resuelve J H = -F (factorizacion LU, sin formar J^{-1})."""
    return np.linalg.solve(J, -F)

def gradiente_descendente(J, b, tol=1e-8, maxit=20000):
    """Maximo descenso sobre phi(H) = 1/2 ||J H - b||^2 (ecuaciones normales), paso exacto."""
    H = np.zeros_like(b); hist = []
    nb = np.linalg.norm(b)
    for k in range(maxit):
        r = b - J @ H
        rel = np.linalg.norm(r) / nb; hist.append(rel)
        if rel < tol: return H, k, hist
        g = J.T @ r                           # -grad phi
        Jg = J @ g
        H = H + (g @ g) / (Jg @ Jg) * g
    return H, maxit, hist

def gradiente_conjugado_cgnr(J, b, tol=1e-8, maxit=20000):
    """Gradiente conjugado sobre J^T J H = J^T b (CGNR). J no es simetrica => CG directo no aplica."""
    H = np.zeros_like(b); r = b.copy(); z = J.T @ r; p = z.copy()
    zz = z @ z; nb = np.linalg.norm(b); hist = []
    for k in range(maxit):
        rel = np.linalg.norm(r) / nb; hist.append(rel)
        if rel < tol: return H, k, hist
        w = J @ p
        a = zz / (w @ w)
        H = H + a * p; r = r - a * w
        z = J.T @ r; zz_new = z @ z
        p = z + (zz_new / zz) * p; zz = zz_new
    return H, maxit, hist

def cg_directo(J, b, tol=1e-8, maxit=2000):
    """CG clasico aplicado directamente a J (valido solo si J fuese simetrica definida positiva)."""
    H = np.zeros_like(b); r = b.copy(); p = r.copy(); rr = r @ r; nb = np.linalg.norm(b); hist = []
    for k in range(maxit):
        rel = np.linalg.norm(r) / nb; hist.append(rel)
        if rel < tol: return H, k, hist
        Jp = J @ p; den = p @ Jp
        if den <= 0 or not np.isfinite(den): return H, k, hist
        a = rr / den
        H = H + a * p; r = r - a * Jp
        rr_new = r @ r; p = r + (rr_new / rr) * p; rr = rr_new
    return H, maxit, hist


# =====================================================================
#  Newton-Raphson generico (el paso lo da la funcion 'paso')
# =====================================================================
def newton(m, paso, guardar=True, verbose=False, tol=TOL, max_it=MAX_IT):
    v = m.v_inicial()
    historia = [v.copy()]; errores = []; extra = []
    for k in range(1, max_it + 1):
        F, J = m.F_J(v)
        out = paso(J, F)
        H, info = out if isinstance(out, tuple) else (out, None)
        v = v + H                                     # x^(k+1) = x^(k) + H^(k)
        eF, eH = np.max(np.abs(F)), np.max(np.abs(H))
        errores.append((k, eF, eH)); extra.append(info)
        if guardar: historia.append(v.copy())
        if verbose: print(f"{k:2d}  {eF:.4e}  {eH:.4e}")
        if eH < tol: break
    return v, historia, errores, extra


def tiempo(f, rep=5):
    """Mediana del tiempo de ejecucion de f() en segundos."""
    ts = []
    for _ in range(rep):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


# =====================================================================
#  1. Revision del avance anterior: Jacobiano e inversa
# =====================================================================
m = Modelo(50, 5)
n, nx, ny = m.n, m.nx, m.ny
N2 = 2 * n
print(f"Malla {nx}x{ny} | nodos N = {n} | ecuaciones 2N = {N2} | Jacobiano {N2}x{N2}")

v0vec = m.v_inicial()
F0, J0 = m.F_J(v0vec)
J0d = J0.toarray()

# (a) Jacobiano analitico vs diferencias finitas centradas
rng = np.random.default_rng(0)
vtest = v0vec + 0.05 * rng.standard_normal(N2)          # punto cualquiera, no solo el inicial
_, Jt = m.F_J(vtest); Jt = Jt.toarray()
eps = 1e-6
Jfd = np.zeros_like(Jt)
for q in range(N2):
    e = np.zeros(N2); e[q] = eps
    Jfd[:, q] = (m.F_J(vtest + e)[0] - m.F_J(vtest - e)[0]) / (2 * eps)
err_jac = np.max(np.abs(Jt - Jfd))
err_jac_rel = np.linalg.norm(Jt - Jfd) / np.linalg.norm(Jt)
print(f"\n[Revision] ||J_analitico - J_dif.finitas||_max = {err_jac:.2e} (relativo Frobenius {err_jac_rel:.2e})")

# (b) inversa: calidad y numero de condicion
Jinv = np.linalg.inv(J0d)
err_inv = np.max(np.abs(J0d @ Jinv - np.eye(N2)))
cond2 = np.linalg.cond(J0d)
nnz = J0.nnz
sim = np.linalg.norm(J0d - J0d.T) / np.linalg.norm(J0d)
ev = np.linalg.eigvalsh((J0d + J0d.T) / 2)
print(f"[Revision] ||J J^-1 - I||_max = {err_inv:.2e} | cond_2(J) = {cond2:.3e}")
print(f"[Revision] nnz(J) = {nnz} de {N2*N2} ({100*nnz/N2**2:.2f}%) | nnz(J^-1) = {np.count_nonzero(np.abs(Jinv) > 1e-14)}")
print(f"[Revision] asimetria ||J-J^T||/||J|| = {sim:.3f} | autovalor minimo de (J+J^T)/2 = {ev[0]:.3e}")

# =====================================================================
#  2. Newton: inversa explicita vs sistema lineal (malla 50x5)
# =====================================================================
print("\n--- Newton con inversa explicita (avance 2) ---")
vA, histA, errA, _ = newton(m, lambda J, F: paso_inversa(J.toarray(), F), verbose=True)
print("--- Newton resolviendo J H = -F (avance 3) ---")
vB, histB, errB, _ = newton(m, lambda J, F: paso_solve(J.toarray(), F), verbose=True)
print(f"Iteraciones: inversa = {len(errA)}, sistema lineal = {len(errB)}")
dif_sol = np.max(np.abs(vA - vB))
resF = np.max(np.abs(m.F_J(vB)[0]))
print(f"max|v_inv - v_solve| = {dif_sol:.2e} | residuo final ||F||inf = {resF:.2e}")

# diferencia paso a paso
dif_it = [float(np.max(np.abs(histA[k] - histB[k]))) for k in range(len(histB))]

# =====================================================================
#  3. Costo computacional
# =====================================================================
Jd, Fv = J0d, F0
t_inv_paso = tiempo(lambda: -np.linalg.inv(Jd) @ Fv, rep=15)
t_sol_paso = tiempo(lambda: np.linalg.solve(Jd, -Fv), rep=15)
t_sp_paso = tiempo(lambda: spla.spsolve(J0.tocsc(), -Fv), rep=15)
t_newt_inv = tiempo(lambda: newton(m, lambda J, F: paso_inversa(J.toarray(), F), guardar=False), rep=5)
t_newt_sol = tiempo(lambda: newton(m, lambda J, F: paso_solve(J.toarray(), F), guardar=False), rep=5)
t_newt_sp = tiempo(lambda: newton(m, lambda J, F: spla.spsolve(J.tocsc(), -F), guardar=False), rep=5)
t_FJ = tiempo(lambda: m.F_J(v0vec), rep=5)
print(f"\nPaso lineal (612x612): inv = {t_inv_paso*1e3:.2f} ms | solve = {t_sol_paso*1e3:.2f} ms | spsolve = {t_sp_paso*1e3:.2f} ms")
print(f"Newton completo: inv = {t_newt_inv*1e3:.1f} ms | solve = {t_newt_sol*1e3:.1f} ms | spsolve = {t_newt_sp*1e3:.1f} ms | (evaluar F,J = {t_FJ*1e3:.1f} ms)")

# escalamiento con el tamano de la malla
mallas = [(50, 5), (100, 10), (150, 15), (200, 20)]
esc = []
print("\n Malla      2N    t_inv[s]  t_solve[s]  t_sparse[s]  inv/solve   mem_densa[MB]  dif_solucion")
for (a, b) in mallas:
    mm = Modelo(a, b); v_ = mm.v_inicial(); F_, J_ = mm.F_J(v_); Jd_ = J_.toarray(); k2 = Jd_.shape[0]
    rep = 3 if k2 < 5000 else 1
    ti = tiempo(lambda: -np.linalg.inv(Jd_) @ F_, rep=rep)
    ts = tiempo(lambda: np.linalg.solve(Jd_, -F_), rep=rep)
    tp = tiempo(lambda: spla.spsolve(J_.tocsc(), -F_), rep=rep)
    d = float(np.max(np.abs(-np.linalg.inv(Jd_) @ F_ - np.linalg.solve(Jd_, -F_))))
    esc.append(dict(Nx=a, Ny=b, dim=k2, t_inv=ti, t_solve=ts, t_sparse=tp, mem_MB=k2 * k2 * 8 / 1e6, dif=d))
    print(f" {a:3d}x{b:<3d} {k2:7d}  {ti:9.4f}  {ts:9.4f}  {tp:10.5f}  {ti/ts:8.1f}   {k2*k2*8/1e6:10.1f}   {d:.1e}")

# malla real 400x40: solo es posible con matriz dispersa
mr = Modelo(400, 40); vr = mr.v_inicial()
t0 = time.perf_counter(); Fr, Jr = mr.F_J(vr); t_build = time.perf_counter() - t0
t0 = time.perf_counter(); Hr = spla.spsolve(Jr.tocsc(), -Fr); t_real = time.perf_counter() - t0
print(f"\nMalla real 400x40: 2N = {Jr.shape[0]}, nnz = {Jr.nnz}, memoria CSR = {(Jr.data.nbytes + Jr.indices.nbytes + Jr.indptr.nbytes)/1e6:.1f} MB, "
      f"densa = {Jr.shape[0]**2*8/1e9:.2f} GB | spsolve de un paso: {t_real:.3f} s (ensamblado {t_build:.1f} s)")
vr_fin, _, errR, _ = newton(mr, lambda J, F: spla.spsolve(J.tocsc(), -F), guardar=False)
print(f"Newton (sparse) malla real: {len(errR)} iteraciones, ||H||inf final = {errR[-1][2]:.2e}")

# =====================================================================
#  4. Gradiente descendente y gradiente conjugado
# =====================================================================
b0 = -F0
print("\n--- Resolver J H = -F en la iteracion 1 con metodos de gradiente ---")
Hex = np.linalg.solve(J0d, b0)
res_g = {}
t = time.perf_counter(); Hcd, kcd, hcd = cg_directo(J0, b0, maxit=2000); tcd = time.perf_counter() - t
print(f"CG clasico sobre J: parada en k = {kcd}, residuo relativo = {hcd[-1]:.2e} (J no es simetrica)")
t = time.perf_counter(); Hg, kg, hg = gradiente_descendente(J0, b0, maxit=20000); tg = time.perf_counter() - t
print(f"Gradiente descendente (ec. normales): {kg} iteraciones, residuo rel. = {hg[-1]:.2e}, t = {tg:.3f} s, err vs exacto = {np.max(np.abs(Hg-Hex)):.2e}")
t = time.perf_counter(); Hc, kc, hc = gradiente_conjugado_cgnr(J0, b0); tc = time.perf_counter() - t
print(f"Gradiente conjugado CGNR: {kc} iteraciones, residuo rel. = {hc[-1]:.2e}, t = {tc:.3f} s, err vs exacto = {np.max(np.abs(Hc-Hex)):.2e}")
cond_nor = np.linalg.cond(J0d.T @ J0d)
print(f"cond_2(J) = {cond2:.2e}, cond_2(J^T J) = {cond_nor:.2e}")
sv = np.linalg.svd(J0d, compute_uv=False)

# Newton inexacto: el paso lineal se calcula con CGNR / GD a tolerancia relativa tol_in
def paso_cgnr(tol_in):
    def f(J, F):
        H, k, _ = gradiente_conjugado_cgnr(J, -F, tol=tol_in)
        return H, k
    return f
def paso_gd(tol_in):
    def f(J, F):
        H, k, _ = gradiente_descendente(J, -F, tol=tol_in, maxit=20000)
        return H, k
    return f

ine = {}
for nombre, fab, tol_in in (("CGNR", paso_cgnr, 1e-6), ("CGNR", paso_cgnr, 1e-10), ("GD", paso_gd, 1e-6)):
    t = time.perf_counter()
    vv, _, ee, ex = newton(m, fab(tol_in), guardar=False)
    dt = time.perf_counter() - t
    tot = int(sum(ex))
    ine[f"{nombre}_{tol_in:g}"] = dict(newton_it=len(ee), inner=[int(x) for x in ex], inner_total=tot, tiempo=dt,
                                       dif=float(np.max(np.abs(vv - vB))), eH=float(ee[-1][2]))
    print(f"Newton + {nombre} (tol interna {tol_in:g}): {len(ee)} it. externas, it. internas = {ex}, total = {tot}, "
          f"t = {dt:.2f} s, max|v-v_LU| = {np.max(np.abs(vv-vB)):.2e}")

# CGNR en la malla grande: iteraciones internas crecen con el tamano
print("\nCGNR (tol 1e-8) en el primer paso lineal segun la malla:")
cg_malla = []
for (a, b_) in mallas:
    mm = Modelo(a, b_); v_ = mm.v_inicial(); F_, J_ = mm.F_J(v_)
    t = time.perf_counter(); _, kk, _ = gradiente_conjugado_cgnr(J_, -F_, maxit=50000); dt = time.perf_counter() - t
    cg_malla.append(dict(Nx=a, Ny=b_, dim=J_.shape[0], it=kk, t=dt))
    print(f"  {a}x{b_}: 2N = {J_.shape[0]}, iteraciones CGNR = {kk}, t = {dt:.3f} s")


# =====================================================================
#  5. Richardson, Jacobi, Gauss-Seidel y criterios de parada
# =====================================================================
from scipy.linalg import solve_triangular
R4 = {}
print("\n================ Metodos iterativos clasicos ================")

# --- 5.1 radios espectrales de las matrices de iteracion (J en v^(0) y en la solucion) ---
_, Jfin = m.F_J(vB); Jfin_d = Jfin.toarray()

def radios(Jd_, omega=None):
    d = np.diag(Jd_)
    rho_J = np.max(np.abs(np.linalg.eigvals(np.eye(len(d)) - Jd_ / d[:, None])))
    DL = np.tril(Jd_)
    rho_GS = np.max(np.abs(np.linalg.eigvals(np.eye(len(d)) - np.linalg.solve(DL, Jd_))))
    lam = np.linalg.eigvals(Jd_)
    ws = np.linspace(1e-3, 2 * np.min(lam.real / np.abs(lam) ** 2), 4000)
    rr = np.array([np.max(np.abs(1 - w * lam)) for w in ws])
    w_opt = ws[np.argmin(rr)]
    return rho_J, rho_GS, w_opt, rr.min(), np.max(np.abs(1 - omega * lam)) if omega else None, lam

rJ0, rGS0, OMEGA, rR0, _, lam0 = radios(J0d)
_, _, _, _, rR_fin, _ = radios(Jfin_d, OMEGA)
rJf, rGSf, wf, rRf, _, _ = radios(Jfin_d)
dd = np.abs(np.diag(J0d)); offs = np.abs(J0d).sum(1) - dd
print(f"J(v0): rho_Jacobi = {rJ0:.5f}, rho_GS = {rGS0:.5f}, omega_opt Richardson = {OMEGA:.4f} (rho = {rR0:.5f}); Re(lambda)min = {lam0.real.min():.3f}")
print(f"J(v*): rho_Jacobi = {rJf:.5f}, rho_GS = {rGSf:.5f}, rho(I-omega J) con omega de v0 = {rR_fin:.5f}")
print(f"Dominancia diagonal: min |a_ii|/sum|a_ij| = {np.min(dd/np.where(offs==0,1e-300,offs)):.3f} (filas no triviales); filas con |a_ii| < suma: {int(np.sum((dd<offs-1e-12)))}")
R4["radios"] = dict(rho_J0=float(rJ0), rho_GS0=float(rGS0), omega=float(OMEGA), rho_R0=float(rR0),
                    rho_Jf=float(rJf), rho_GSf=float(rGSf), rho_Rf=float(rR_fin),
                    relam_min=float(lam0.real.min()), relam_max=float(lam0.real.max()),
                    filas_no_dom=int(np.sum(dd < offs - 1e-12)))

# --- 5.2 resolutores y conteo de operaciones ---
def preparar(J, metodo, omega=None):
    """Devuelve (paso, flops_por_iteracion): H <- H + paso(r), con r = b - J H."""
    mm_ = J.shape[0]
    base = 2 * J.nnz + 2 * mm_ + mm_          # matvec + norma del residuo + H + paso
    if metodo == "richardson":
        return (lambda r: omega * r), base + mm_
    if metodo == "jacobi":
        d = J.diagonal()
        return (lambda r: r / d), base + mm_
    if metodo == "gs":
        DL = np.tril(J.toarray()); nDL = int(np.count_nonzero(DL))
        return (lambda r: solve_triangular(DL, r, lower=True, check_finite=False)), base + 2 * nDL
    raise ValueError(metodo)

def iterativo(J, b, metodo, tol=1e-8, maxit=200000, crit="res", omega=None, H0=None):
    """Resuelve J H = b partiendo de H0 (por defecto el mismo valor inicial H = 0 en cada paso de Newton).
    crit = 'res': ||b - J H|| / ||b|| < tol ;  crit = 'dif': ||H_{k+1} - H_k||_inf < tol."""
    paso, fl = preparar(J, metodo, omega)
    H = np.zeros_like(b) if H0 is None else H0.copy(); nb = np.linalg.norm(b); hist = []
    for k in range(maxit):
        r = b - J @ H; rel = np.linalg.norm(r) / nb; hist.append(rel)
        if crit == "res" and rel < tol: return H, k, hist, fl
        dH = paso(r)
        H = H + dH
        if crit == "dif" and np.max(np.abs(dH)) < tol: return H, k + 1, hist, fl
    return H, maxit, hist, fl

print("\n--- Primer sistema lineal J H = -F (612x612), residuo relativo < 1e-8 ---")
R4["lineal"] = {}; H_hist = {}
for nom, met, om in (("Richardson", "richardson", OMEGA), ("Jacobi", "jacobi", None), ("Gauss-Seidel", "gs", None)):
    t = time.perf_counter(); Hh, kk, hh, fl = iterativo(J0, b0, met, omega=om); dt = time.perf_counter() - t
    R4["lineal"][nom] = dict(it=int(kk), t=dt, err=float(np.max(np.abs(Hh - Hex))), flops_it=int(fl), flops=int(kk * fl))
    H_hist[nom] = hh
    print(f"{nom:13s}: {kk:6d} it., t = {dt:.3f} s, err vs LU = {np.max(np.abs(Hh-Hex)):.2e}, flops/it = {fl}, flops totales = {kk*fl:.3e}")
m_ = N2
R4["lineal"]["GD"] = dict(it=int(kg), t=tg, err=float(np.max(np.abs(Hg - Hex))))
R4["lineal"]["CGNR"] = dict(it=int(kc), t=tc, err=float(np.max(np.abs(Hc - Hex))))
R4["flops_directos"] = dict(inversa=int(2 * m_ ** 3 + 2 * m_ ** 2), lu=int(2 * m_ ** 3 // 3 + 2 * m_ ** 2))
print(f"Directos (denso, por paso): inversa = {2*m_**3+2*m_**2:.3e} flops, LU = {2*m_**3//3+2*m_**2:.3e} flops")

# --- 5.3 criterios de parada del sistema lineal interno: residuo vs diferencia entre iterados ---
print("\n--- Criterio interno: residuo relativo < 1e-8  vs  ||H_{k+1}-H_k||_inf < 1e-8 ---")
R4["crit_interno"] = {}
for nom, met, om in (("Jacobi", "jacobi", None), ("Gauss-Seidel", "gs", None), ("Richardson", "richardson", OMEGA)):
    out = {}
    for crit in ("res", "dif"):
        Hh, kk, _, _ = iterativo(J0, b0, met, crit=crit, omega=om)
        out[crit] = dict(it=int(kk), err=float(np.max(np.abs(Hh - Hex))))
    R4["crit_interno"][nom] = out
    print(f"{nom:13s}: residuo -> {out['res']['it']} it., error {out['res']['err']:.1e} | diferencia -> {out['dif']['it']} it., error {out['dif']['err']:.1e}")

# --- 5.4 Newton inexacto con Richardson / Jacobi / Gauss-Seidel (mismo H0 = 0 en cada iteracion de Newton) ---
print("\n--- Newton con paso lineal iterativo (H inicial = 0 en cada iteracion de Newton) ---")
R4["newton"] = {}
def paso_clasico(met, tol_in, om=None):
    def f(J, F):
        H, k, _, fl = iterativo(J, -F, met, tol=tol_in, omega=om)
        return H, (k, fl)
    return f
for nom, met, om in (("Richardson", "richardson", OMEGA), ("Jacobi", "jacobi", None), ("Gauss-Seidel", "gs", None)):
    for tol_in in (1e-6, 1e-10):
        t = time.perf_counter(); vv, _, ee, ex = newton(m, paso_clasico(met, tol_in, om), guardar=False); dt = time.perf_counter() - t
        inner = [int(a) for a, _ in ex]; flt = int(sum(a * f for a, f in ex))
        R4["newton"][f"{nom}_{tol_in:g}"] = dict(newton_it=len(ee), inner=inner, inner_total=sum(inner), flops=flt, t=dt,
                                                dif=float(np.max(np.abs(vv - vB))))
        print(f"{nom:13s} tol {tol_in:g}: {len(ee)} it. Newton, internas = {inner}, total = {sum(inner)}, flops = {flt:.3e}, "
              f"t = {dt:.2f} s, max|v - v_LU| = {np.max(np.abs(vv - vB)):.1e}")
R4["newton"]["flops_directos_5it"] = dict(inversa=int(5 * R4["flops_directos"]["inversa"]), lu=int(5 * R4["flops_directos"]["lu"]))

# --- 5.5 criterios de parada EXTERNOS de Newton ---
print("\n--- Criterios de parada de Newton (8 iteraciones; v* = v_8) ---")
vv = m.v_inicial(); trayect = [vv.copy()]; Hs = []
for k in range(8):
    F_, J_ = m.F_J(vv); Hk = np.linalg.solve(J_.toarray(), -F_); vv = vv + Hk; trayect.append(vv.copy()); Hs.append(Hk)
vstar = trayect[-1]
filas = []
for k in range(1, 7):
    vk = trayect[k]
    Fk = np.max(np.abs(m.F_J(vk)[0])); Hn = np.max(np.abs(Hs[k - 1]))
    rel = np.linalg.norm(Hs[k - 1]) / np.linalg.norm(vk); err = np.max(np.abs(vk - vstar))
    filas.append(dict(k=k, F=float(Fk), H=float(Hn), rel=float(rel), err=float(err)))
    print(f" k = {k}: ||F(v_k)|| = {Fk:.2e} | ||H_k|| = {Hn:.2e} | ||H_k||/||v_k|| = {rel:.2e} | error real ||v_k - v*|| = {err:.2e}")
R4["crit_externo"] = filas
for nombre, clave in (("||H_k||inf < 1e-8", "H"), ("||F(v_k)||inf < 1e-8", "F"), ("||H_k||/||v_k|| < 1e-8", "rel")):
    kp = next((f["k"] for f in filas if f[clave] < 1e-8), None)
    print(f"  {nombre}: primera iteracion que lo cumple = {kp}")


# --- 5.7 escalamiento de Jacobi y Gauss-Seidel con la malla (primer sistema lineal, residuo rel. < 1e-8) ---
print("\n--- Escalamiento de las iteraciones internas con la malla ---")
R4["escala_it"] = []
for (a, b_) in mallas:
    mm = Modelo(a, b_); v_ = mm.v_inicial(); F_, J_ = mm.F_J(v_)
    fila = dict(Nx=a, Ny=b_, dim=int(J_.shape[0]))
    _, kj, _, flj = iterativo(J_, -F_, "jacobi", maxit=100000)
    fila.update(jacobi_it=int(kj), jacobi_flops=int(kj * flj))
    if J_.shape[0] <= 5000:
        _, kg_, _, flg = iterativo(J_, -F_, "gs", maxit=100000)
        fila.update(gs_it=int(kg_), gs_flops=int(kg_ * flg))
    R4["escala_it"].append(fila)
    print(f"  {a}x{b_}: 2N = {fila['dim']}, Jacobi = {kj} it., GS = {fila.get('gs_it', 'n/d')} it., CGNR = "
          f"{[c for c in cg_malla if c['Nx'] == a][0]['it']} it.")

# --- 5.6 figura: convergencia de todos los resolutores del primer sistema lineal ---
plt.figure(figsize=(6.4, 4))
for nom, hh in H_hist.items(): plt.loglog(np.arange(1, len(hh) + 1), hh, label=f"{nom} ({len(hh)-1} it.)")
plt.loglog(np.arange(1, len(hg) + 1), hg, "--", label=f"Grad. descendente ({kg} it.)")
plt.loglog(np.arange(1, len(hc) + 1), hc, "--", label=f"Grad. conjugado CGNR ({kc} it.)")
plt.axhline(1e-8, color="gray", ls=":", lw=1)
plt.xlabel("Iteracion interna"); plt.ylabel(r"$\|JH+F\|/\|F\|$"); plt.grid(True, which="both", alpha=.3); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig("fig3/iterativos.png", dpi=160); plt.close()

# =====================================================================
#  Salidas: CSV, figuras, JSON
# =====================================================================
campo = lambda vec: (vec[:n].reshape(nx, ny).T, vec[n:].reshape(nx, ny).T)
VX = [campo(h)[0] for h in histB]; VY = [campo(h)[1] for h in histB]
K = len(histB)

with open("solucion_v3.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["iteracion", "i", "j", "vx", "vy"])
    for k in range(K):
        for i in range(nx):
            for j in range(ny):
                w.writerow([k, i, j, f"{VX[k][j, i]:.10e}", f"{VY[k][j, i]:.10e}"])

def mapas(Ms, titulo, cmap, lim, fname):
    cols = 2; rows = int(np.ceil(K / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(11, 1.9 * rows + 0.3), squeeze=False)
    for idx in range(rows * cols):
        a = ax[idx // cols, idx % cols]
        if idx >= K: a.axis("off"); continue
        im = a.imshow(Ms[idx], origin="lower", cmap=cmap, aspect="auto",
                      extent=[-0.5, m.Nx + 0.5, -0.5, m.Ny + 0.5], vmin=lim[0], vmax=lim[1])
        a.set_title(f"{titulo} - iteracion {idx}" + (" (inicial)" if idx == 0 else ""), fontsize=9)
        a.set_xlabel("i (direccion x)", fontsize=8); a.set_ylabel("j (direccion y)", fontsize=8)
        a.tick_params(labelsize=7); plt.colorbar(im, ax=a, fraction=0.03, pad=0.02)
    plt.tight_layout(); plt.savefig(fname, dpi=160); plt.close()

lim_vy = np.abs(VY[0]).max()
mapas(VX, "vx", "inferno", (0, V0), "fig3/vx_iteraciones.png")
mapas(VY, "vy", "coolwarm", (-lim_vy, lim_vy), "fig3/vy_iteraciones.png")

# error por iteracion (ambos metodos)
it = [e[0] for e in errB]
plt.figure(figsize=(6, 3.8))
plt.semilogy(it, [e[1] for e in errB], "o-", label=r"$\|F(v_{k-1})\|_\infty$")
plt.semilogy(it, [e[2] for e in errB], "s-", label=r"$\|H_k\|_\infty$")
plt.axhline(TOL, color="gray", ls="--", lw=1, label="tolerancia")
plt.xlabel("Iteracion k"); plt.ylabel("Error (norma infinito)")
plt.grid(True, which="both", alpha=.3); plt.legend(); plt.xticks(it)
plt.tight_layout(); plt.savefig("fig3/error.png", dpi=160); plt.close()

# solucion final
fig, ax = plt.subplots(2, 1, figsize=(10, 3.5))
im = ax[0].imshow(VX[-1], origin="lower", cmap="inferno", aspect="auto", extent=[-0.5, m.Nx + 0.5, -0.5, m.Ny + 0.5])
ax[0].set_title("vx - solucion final"); plt.colorbar(im, ax=ax[0], fraction=0.025, pad=0.02)
im = ax[1].imshow(VY[-1], origin="lower", cmap="coolwarm", aspect="auto", extent=[-0.5, m.Nx + 0.5, -0.5, m.Ny + 0.5],
                  vmin=-lim_vy, vmax=lim_vy)
ax[1].set_title("vy - solucion final"); plt.colorbar(im, ax=ax[1], fraction=0.025, pad=0.02)
for a in ax: a.set_xlabel("i (direccion x)"); a.set_ylabel("j (direccion y)")
plt.tight_layout(); plt.savefig("fig3/final.png", dpi=160); plt.close()

# costo: tiempo vs tamano
dims = [e["dim"] for e in esc]
plt.figure(figsize=(6, 3.8))
plt.loglog(dims, [e["t_inv"] for e in esc], "o-", label="inversa explicita")
plt.loglog(dims, [e["t_solve"] for e in esc], "s-", label="sistema lineal (LU densa)")
plt.loglog(dims, [e["t_sparse"] for e in esc], "^-", label="sistema lineal (LU dispersa)")
plt.xlabel("Dimension 2N del sistema"); plt.ylabel("Tiempo de un paso [s]")
plt.grid(True, which="both", alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig("fig3/costo.png", dpi=160); plt.close()

# convergencia de los metodos de gradiente
plt.figure(figsize=(6, 3.8))
plt.loglog(np.arange(1, len(hg) + 1), hg, label=f"Gradiente descendente ({kg} it.)")
plt.loglog(np.arange(1, len(hc) + 1), hc, label=f"Gradiente conjugado CGNR ({kc} it.)")
plt.axhline(1e-8, color="gray", ls="--", lw=1)
plt.xlabel("Iteracion interna"); plt.ylabel(r"$\|JH+F\|/\|F\|$")
plt.grid(True, which="both", alpha=.3); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig("fig3/gradientes.png", dpi=160); plt.close()

# valores singulares
plt.figure(figsize=(6, 3.4))
plt.semilogy(sv, ".", ms=3)
plt.xlabel("indice"); plt.ylabel(r"valor singular de $J$"); plt.grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.savefig("fig3/svd.png", dpi=160); plt.close()

json.dump(dict(
    errA=errA, errB=errB, dif_it=dif_it, dif_sol=float(dif_sol), resF=float(resF),
    err_jac=float(err_jac), err_jac_rel=float(err_jac_rel), err_inv=float(err_inv), cond2=float(cond2),
    cond_normal=float(cond_nor), nnz=int(nnz), nnz_inv=int(np.count_nonzero(np.abs(Jinv) > 1e-14)), asim=float(sim),
    ev_min_sym=float(ev[0]), sv_min=float(sv[-1]), sv_max=float(sv[0]),
    t_paso=dict(inv=t_inv_paso, solve=t_sol_paso, sparse=t_sp_paso),
    t_newton=dict(inv=t_newt_inv, solve=t_newt_sol, sparse=t_newt_sp, FJ=t_FJ),
    escala=esc,
    real=dict(dim=int(Jr.shape[0]), nnz=int(Jr.nnz), t_paso=t_real, t_build=t_build, it=len(errR), eH=float(errR[-1][2])),
    cd=dict(it=int(kcd), res=float(hcd[-1])),
    gd=dict(it=int(kg), res=float(hg[-1]), t=tg, err=float(np.max(np.abs(Hg - Hex)))),
    cgnr=dict(it=int(kc), res=float(hc[-1]), t=tc, err=float(np.max(np.abs(Hc - Hex)))),
    inexacto=ine, cg_malla=cg_malla, R4=R4,
    VXfinal=VX[-1].tolist(), maxvy=[float(np.abs(M).max()) for M in VY],
), open("resultados3.json", "w"), indent=1)
print("\nListo: fig3/, solucion_v3.csv, resultados3.json")
