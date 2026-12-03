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


