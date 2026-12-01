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
