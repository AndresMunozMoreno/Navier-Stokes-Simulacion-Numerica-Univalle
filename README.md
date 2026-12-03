# Navier-Stokes 2D estacionario: Newton-Raphson y reconstrucción de malla

**Universidad del Valle**  
**Curso:** Simulación y Computación Numérica

## Integrantes

| Nombre                       | Código  |
|------------------------------|---------|
| Juan Manuel Muñoz Delgado    | 2436424 |
| Andrés Felipe Muñoz Moreno   | 2438908 |
| Juan Camilo Ramos Hoyos      | 2438212 |
| Alejandro Cardona Arellano   | 2439107 |

---

## Descripción

Este proyecto resuelve numéricamente las ecuaciones de **Navier-Stokes en 2D en estado estacionario** para un flujo en un canal, con viscosidad $\nu = 1$ y gradiente de presión nulo ($\nabla P = 0$). La discretización usa diferencias finitas centradas y el sistema no lineal resultante se resuelve con el método de **Newton-Raphson**.

El trabajo avanza en tres etapas:

1. **Solución en malla reducida (50×5)** con Newton-Raphson, comparando el paso con inversa explícita frente a resolver el sistema lineal.
2. **Análisis de métodos de resolución del sistema lineal** (directos e iterativos) y de su costo computacional.
3. **Entrega final:** reconstrucción de la malla original (400×40) a partir de la solución de la malla reducida mediante interpolación con spline cúbico natural 2D, validada contra la solución obtenida directamente en la malla fina.

## Modelo matemático

Para cada nodo interior y para cada componente $A \in \{v_x, v_y\}$, la ecuación discreta es:

$$
4A_{i,j} - \left(A_{i+1,j} + A_{i-1,j} + A_{i,j+1} + A_{i,j-1}\right)
+ \frac{h}{2}\left[v_{x,ij}\,(A_{i+1,j} - A_{i-1,j}) + v_{y,ij}\,(A_{i,j+1} - A_{i,j-1})\right] = 0
$$

**Condiciones de frontera**

- Entrada ($i = 0$): $v_x = v_0 = 1$, $v_y = 0$ (las esquinas de la entrada valen 0).
- Paredes superior e inferior: $v_x = v_y = 0$ (no deslizamiento).
- Salida ($i = N_x$): nodos libres, con el vecino exterior igual a 0.

**Newton-Raphson.** Con $F(v) = 0$ y su Jacobiano $J(v)$, en cada iteración se resuelve

$$
J(v_k)\,H_k = -F(v_k), \qquad v_{k+1} = v_k + H_k
$$

sin formar la inversa de $J$. El criterio de parada es $\lVert H_k \rVert_\infty < 10^{-8}$.

## Estructura del repositorio

| Archivo                       | Contenido |
|-------------------------------|-----------|
| `navier_newton_v4.py`         | Tercer avance. Verifica el Jacobiano contra diferencias finitas, compara Newton con inversa explícita vs. sistema lineal, analiza el costo al crecer la malla y estudia Gradiente Descendente, Gradiente Conjugado (CGNR), Richardson, Jacobi y Gauss-Seidel para $JH = -F$, junto con los criterios de parada internos y externos. Genera `solucion_v3.csv`, `resultados3.json` y las figuras en `fig3/`. |
| `solucion_v3.csv`             | Solución de Newton en la malla 50×5 (columnas `iteracion,i,j,vx,vy`). Es la entrada de los scripts de la entrega final. |
| `interpolacion_final.py`      | Reconstruye la malla 400×40 desde la 50×5 con spline cúbico natural 2D, aplica un limitador de cota e impone las condiciones de frontera exactas. Genera mapas de calor y `interpolado_400x40.csv`. |
| `validacion_malla_fina.py`    | Resuelve directamente la malla 400×40 con Newton + LU dispersa y compara contra la reconstrucción. Calcula errores, estabilidad y costo. Genera figuras y `resultados_validacion.json`. |
| `requirements.txt`            | Dependencias de Python. |

## Requisitos

- Python 3.9 o superior
- `numpy`, `scipy`, `matplotlib`

```bash
pip install -r requirements.txt
```

## Cómo ejecutar

Ejecuta los scripts desde la carpeta del repositorio.

```bash
# 1. Tercer avance (genera solucion_v3.csv, resultados3.json y fig3/)
python navier_newton_v4.py

# 2. Interpolación 50x5 -> 400x40 (usa solucion_v3.csv)
python interpolacion_final.py

# 3. Validación contra la solución directa en la malla fina
python validacion_malla_fina.py
```

Los scripts 2 y 3 aceptan opcionalmente la ruta del CSV como argumento:

```bash
python validacion_malla_fina.py ruta/a/solucion_v3.csv
```

**Notas**

- `navier_newton_v4.py` incluye pruebas con matrices densas y barridos de varias mallas, por lo que puede tardar varios minutos. Además, **sobrescribe** `solucion_v3.csv`.
- Las figuras de la entrega final se guardan en `figuras_final/` (PNG a 300 dpi).
- El código dentro de `navier_newton_v4.py` menciona `navier_newton_v3.py` en su cabecera; se refiere a este mismo archivo (el nombre se conservó del avance anterior).

## Resultados de la validación

Valores obtenidos al ejecutar `validacion_malla_fina.py`. Los tiempos dependen de la máquina y son orientativos.

**Costo computacional**

| Malla                     | Dimensión del sistema (2N) | nnz(J)  | Iter. Newton | Tiempo de Newton |
|---------------------------|----------------------------|---------|--------------|------------------|
| Reducida 50×5             | 612                        | 2 604   | 5            | ≈ 0,02 s         |
| Original 400×40           | 32 882                     | 188 804 | 6            | ≈ 2,2 s          |
| Interpolación (spline 2D) | —                          | —       | —            | ≈ 1,2 ms         |

Resolver directamente la malla original implica un sistema ~54 veces más grande y un tiempo ~111 veces mayor que resolver la reducida e interpolar. Una matriz densa de ese tamaño ocuparía más de 8 GB, por lo que la matriz dispersa es indispensable.

**Dos pruebas de validación**

- **(A) Referencia del proyecto:** se compara la reconstrucción con la malla original resuelta con $h = 1$. El error es grande (máximo ≈ 0,82; error relativo L2 ≈ 0,76). Esto es esperable: con $h = 1$, la malla 50×5 representa un dominio físico distinto (50×5) al de la malla 400×40, así que ambas son soluciones de problemas físicos diferentes y los nodos que coinciden en índice no tienen el mismo valor. Por eso esta prueba no mide la calidad de la interpolación en sí.
- **(B) Consistencia de la interpolación:** se resuelve la malla 400×40 con $h = 1/8$ sobre el mismo dominio físico $[0,50]\times[0,5]$ de la malla reducida (reducción fiel 8:1). Aquí el error medio de $v_x$ es ≈ $1{,}4\times10^{-3}$ y el error relativo L2 ≈ 0,085. El error máximo (≈ 0,43) se concentra cerca de la entrada, donde hay una discontinuidad entre el valor impuesto en $x=0$ y el borde; para $x \ge 5$ el error máximo baja a ≈ $1{,}9\times10^{-3}$.

**Estabilidad del esquema centrado.** Al resolver la malla reducida con $h = 8$ (número de Reynolds de celda $Re_h = 8$), Newton **no converge** en 50 iteraciones. Esto muestra que no se puede obtener la malla gruesa simplemente escalando el paso del esquema original, y justifica el enfoque de resolver con $h = 1$ en la malla reducida y luego interpolar.

**Observación sobre el spline.** El spline cúbico natural oscila cerca de la discontinuidad de la entrada; por eso se aplica un limitador que recorta el valor interpolado al rango $[\min, \max]$ de los datos reducidos, y luego se imponen las fronteras exactas.

## Salidas generadas

| Script                     | Salidas |
|----------------------------|---------|
| `navier_newton_v4.py`      | `solucion_v3.csv`, `resultados3.json`, `fig3/*.png` |
| `interpolacion_final.py`   | `interpolado_400x40.csv`, `resultados_interpolacion.json`, `figuras_final/*.png` |
| `validacion_malla_fina.py` | `resultados_validacion.json`, `figuras_final/*.png` |

Estos archivos se regeneran al ejecutar los scripts, por lo que no es necesario versionarlos (con excepción de `solucion_v3.csv`, que es entrada de los demás scripts).

## Créditos

Proyecto desarrollado por el grupo indicado arriba para el curso **Simulación y Computación Numérica** de la **Universidad del Valle**.
