# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: my_math.py
# Metodos numericos genericos: caseros (my_...) y de librerias (numpy/scipy).
# Aqui no hay datos fisicos ni graficas, solo matematicas reutilizables.
# ****************************************************************************

from numpy import (argmax, outer, zeros, diag, diagflat, tril, triu, dot,      # apartado 1
                   vander, polyfit, polyval, mean, sum,                        # apartado 2
                   concatenate, cumsum, diff,                                  # apartado 3
                   clip, searchsorted, stack, interp,                          # apartado 4
                   gradient)                                                   # apartado 5
from numpy.linalg import norm, solve
from scipy.linalg import lu_factor, lu_solve
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import newton


# ----------------------------------------------------------------------------
# APARTADO 1: SISTEMAS DE ECUACIONES LINEALES  A x = b
# ----------------------------------------------------------------------------

def my_gauss(A, b):
    """Eliminacion de Gauss con pivoteo parcial + sustitucion regresiva."""
    A, b = A.astype(float), b.astype(float)   # copias: no modificamos los originales
    N = len(b)

    # 1) Eliminacion hacia delante: hacemos ceros bajo la diagonal
    for i in range(N):
        p = i + argmax(abs(A[i:, i]))              # fila con el mayor pivote
        A[[i, p]], b[[i, p]] = A[[p, i]], b[[p, i]]  # intercambio de filas
        c = A[i+1:, i] / A[i, i]                   # multiplicadores de todas las filas de abajo
        A[i+1:] -= outer(c, A[i])                  # todas las filas a la vez (vectorizado)
        b[i+1:] -= c * b[i]

    # 2) Sustitucion regresiva: despejamos de la ultima incognita a la primera
    x = zeros(N)
    for i in range(N-1, -1, -1):
        x[i] = (b[i] - dot(A[i, i+1:], x[i+1:])) / A[i, i]
    return x


def my_jacobi(A, b, tol=1e-10, max_iter=500):
    """Jacobi: A = D + R  ->  x(k+1) = (b - R x(k)) / D. Devuelve (x, iteraciones)."""
    D = diag(A)                # vector con la diagonal
    R = A - diagflat(D)        # resto de la matriz (sin diagonal)
    x, k, error = zeros(len(b)), 0, 1.0
    while error > tol and k < max_iter:
        x_new = (b - R @ x) / D
        error, x, k = norm(x_new - x), x_new, k + 1
    return x, k


def my_gauss_seidel(A, b, tol=1e-10, max_iter=500):
    """Gauss-Seidel: A = L + U  ->  L x(k+1) = b - U x(k). Devuelve (x, iteraciones)."""
    L = tril(A)                # triangular inferior (con diagonal)
    U = triu(A, 1)             # triangular superior (sin diagonal)
    x, k, error = zeros(len(b)), 0, 1.0
    while error > tol and k < max_iter:
        x_new = my_gauss(L, b - U @ x)   # reutilizamos nuestro propio Gauss
        error, x, k = norm(x_new - x), x_new, k + 1
    return x, k


def gauss_numpy(A, b):
    """Gauss de libreria: numpy.linalg.solve (LAPACK, eliminacion con pivoteo)."""
    return solve(A, b)


def lu_scipy(A, b):
    """Factorizacion LU de libreria: A = P L U, y resolucion por sustitucion."""
    return lu_solve(lu_factor(A), b)


# ----------------------------------------------------------------------------
# APARTADO 2: REGRESION LINEAL (minimos cuadrados)
# ----------------------------------------------------------------------------

def my_regresion(x, y):
    """Minimos cuadrados casero: ecuacion normal (X^T X) theta = X^T y (week 7)."""
    X = vander(x, 2)                   # matriz de Vandermonde: columnas [x, 1]
    return solve(X.T @ X, X.T @ y)     # [pendiente, ordenada]


def regresion_numpy(x, y):
    """Minimos cuadrados con numpy (polyfit de grado 1)."""
    return polyfit(x, y, 1)            # [pendiente, ordenada]


def r2(x, y, theta):
    """Coeficiente de determinacion R^2 (1 = ajuste perfecto)."""
    y_ajuste = polyval(theta, x)
    return 1 - sum((y - y_ajuste)**2) / sum((y - mean(y))**2)


# ----------------------------------------------------------------------------
# APARTADO 3: INTEGRACION NUMERICA (acumulada)
# ----------------------------------------------------------------------------

def my_trapecio(x, y):
    """Trapecio acumulado: I_k = sum_{i<k} (x_{i+1}-x_i) * (y_i + y_{i+1}) / 2.
    Devuelve la integral desde x_0 hasta CADA nodo x_k (empieza en 0)."""
    areas = diff(x) * (y[:-1] + y[1:]) / 2      # area de cada trapecio
    return concatenate(([0], cumsum(areas)))    # suma acumulada de las areas


def my_simpson(x, y):
    """Simpson acumulado (paso constante y numero de intervalos PAR).
    Cada parabola cubre 2 intervalos: dx/3 * (y_i + 4 y_{i+1} + y_{i+2}).
    Devuelve la integral en los nodos pares x_0, x_2, x_4, ..."""
    dx = x[1] - x[0]
    areas = dx / 3 * (y[:-2:2] + 4 * y[1:-1:2] + y[2::2])   # area de cada parabola
    return concatenate(([0], cumsum(areas)))


def integracion_numpy(x, y):
    """Trapecio acumulado de libreria (scipy.integrate.cumulative_trapezoid)."""
    return cumulative_trapezoid(y, x, initial=0)


# ----------------------------------------------------------------------------
# APARTADO 4: INTERPOLACION LINEAL 1D A TROZOS (una recta entre cada 2 nodos)
# ----------------------------------------------------------------------------

def tramo(x_tab, x):
    """Indice i del tramo [x_i, x_i+1] de la tabla en el que cae cada x."""
    return clip(searchsorted(x_tab, x) - 1, 0, len(x_tab) - 2)


def my_interpolacion_vandermonde(x_tab, y_tab, x):
    """En cada tramo resuelve el sistema de Vandermonde 2x2  [1 x_i; 1 x_i+1] c = y
    para la recta y = c0 + c1 x. Todos los tramos se resuelven de golpe."""
    V = vander(x_tab, 2, increasing=True)              # filas [1, x_i]
    c = solve(stack((V[:-1], V[1:]), axis=1),          # (6 tramos, 2, 2)
              stack((y_tab[:-1], y_tab[1:]), axis=1)[..., None])[..., 0]
    i = tramo(x_tab, x)
    return c[i, 0] + c[i, 1] * x


def my_interpolacion_lagrange(x_tab, y_tab, x):
    """Polinomio de Lagrange de grado 1 en cada tramo:
    y = y_i (x - x_i+1)/(x_i - x_i+1) + y_i+1 (x - x_i)/(x_i+1 - x_i)"""
    i = tramo(x_tab, x)
    x0, x1, y0, y1 = x_tab[i], x_tab[i + 1], y_tab[i], y_tab[i + 1]
    return y0 * (x - x1) / (x0 - x1) + y1 * (x - x0) / (x1 - x0)


def interpolacion_numpy(x_tab, y_tab, x):
    """Interpolacion lineal de libreria (numpy.interp)."""
    return interp(x, x_tab, y_tab)


# ----------------------------------------------------------------------------
# APARTADO 5: DERIVACION NUMERICA (vectorizada con slicing, sin bucles)
# ----------------------------------------------------------------------------

def my_3ptos_centrales(t, f):
    """f'(t_i) = (f_{i+1} - f_{i-1}) / (t_{i+1} - t_{i-1}).  Puntos interiores. Error O(h^2)."""
    return (f[2:] - f[:-2]) / (t[2:] - t[:-2])


def my_adelantada(t, f):
    """1er orden: f'(t_i) = (f_{i+1} - f_i) / (t_{i+1} - t_i).  Error O(h). (Enunciado: extremo inicial)"""
    return (f[1:] - f[:-1]) / (t[1:] - t[:-1])


def my_retrasada(t, f):
    """1er orden: f'(t_i) = (f_i - f_{i-1}) / (t_i - t_{i-1}).  Error O(h). (Enunciado: extremo final)"""
    return (f[1:] - f[:-1]) / (t[1:] - t[:-1])


# Alternativa de 2o orden para los extremos (se usa solo para comparar)
def my_3ptos_adelantados(t, f):
    """f'(t_i) = (-3 f_i + 4 f_{i+1} - f_{i+2}) / (2h).  Usa el punto y los 2 siguientes."""
    h = t[1] - t[0]
    return (-3*f[:-2] + 4*f[1:-1] - f[2:]) / (2*h)


def my_3ptos_retrasados(t, f):
    """f'(t_i) = (3 f_i - 4 f_{i-1} + f_{i-2}) / (2h).  Usa el punto y los 2 anteriores."""
    h = t[1] - t[0]
    return (3*f[2:] - 4*f[1:-1] + f[:-2]) / (2*h)


def derivacion(t, f):
    """numpy: centrales en el interior y 1er orden en los extremos (edge_order=1)."""
    return gradient(f, t, edge_order=1)


# ----------------------------------------------------------------------------
# APARTADO 6: CEROS DE FUNCIONES  f(x) = 0
# Sin bucles: cada iteracion es una llamada recursiva (la funcion se llama
# a si misma con el nuevo valor hasta cumplir la tolerancia).
# ----------------------------------------------------------------------------

def my_newton(f, x, tol=1e-10, h=1e-5):
    """Newton-Raphson: x_{k+1} = x_k - f(x_k)/f'(x_k).
    f'(x) con diferencias centrales de 3 puntos (como en el apartado 5)."""
    dx = -f(x) / ((f(x + h) - f(x - h)) / (2 * h))
    return x + dx if abs(dx) < tol else my_newton(f, x + dx, tol, h)


def my_biseccion(f, a, b, tol=1e-10):
    """Biseccion: parte [a, b] por la mitad y se queda con la mitad
    donde f cambia de signo (f(a) * f(m) <= 0)."""
    m = (a + b) / 2
    if b - a < tol:
        return m
    return my_biseccion(f, a, m, tol) if f(a) * f(m) <= 0 else my_biseccion(f, m, b, tol)


def ecuacion_no_lineal_scipy(f, x0):
    """Version de libreria (scipy.optimize.newton, como en week9)."""
    return newton(f, x0)
