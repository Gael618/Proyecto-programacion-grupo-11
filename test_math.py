# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: test_math.py
# Pruebas de los metodos numericos de my_math.py (funciones, sin clases).
# Cada prueba usa un problema INVENTADO cuya solucion exacta conocemos, y
# comprueba que nuestro metodo la encuentra. Tambien se prueba que las
# protecciones del codigo (pivote nulo, derivada nula, etc.) avisan con un
# error en vez de dar un resultado falso o quedarse en un bucle.
# Uso:  python test_math.py
# ****************************************************************************

import numpy as np
from numpy.testing import assert_allclose

import my_math


def lanza_error(funcion, *argumentos):
    """Devuelve True si funcion(*argumentos) lanza ValueError (la proteccion ha saltado)."""
    try:
        funcion(*argumentos)
    except ValueError:
        return True
    return False


# ---------------- Apartado 1: sistemas lineales ----------------

def test_sistemas_lineales():
    """A x = b con solucion conocida x = [1, 2, 3] y matriz diagonalmente dominante."""
    A = np.array([[4.0, 1.0, 0.0],
                  [1.0, 5.0, 2.0],
                  [0.0, 2.0, 6.0]])
    x_exacta = np.array([1.0, 2.0, 3.0])
    b = A @ x_exacta

    x_jac, it_jac = my_math.my_jacobi(A, b)
    x_gs, it_gs = my_math.my_gauss_seidel(A, b)

    assert_allclose(my_math.my_gauss(A, b), x_exacta, atol=1e-12)
    assert_allclose(x_jac, x_exacta, atol=1e-8)
    assert_allclose(x_gs, x_exacta, atol=1e-8)
    assert_allclose(my_math.gauss_numpy(A, b), x_exacta, atol=1e-12)
    assert_allclose(my_math.lu_scipy(A, b), x_exacta, atol=1e-12)
    # Gauss-Seidel usa los valores nuevos en cuanto los tiene: necesita menos iteraciones
    assert it_gs < it_jac


# ---------------- Apartado 2: regresion lineal ----------------

def test_regresion():
    """Puntos exactos de la recta y = 2 x + 3: el ajuste debe dar pendiente 2, ordenada 3 y R^2 = 1."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.0 * x + 3.0

    theta = my_math.my_regresion(x, y)
    assert_allclose(theta, [2.0, 3.0], atol=1e-10)
    assert_allclose(my_math.regresion_numpy(x, y), theta, atol=1e-10)
    assert abs(my_math.r2(x, y, theta) - 1.0) < 1e-12


# ---------------- Apartado 3: integracion ----------------

def test_integracion():
    """Integral de 3 x^2 en [0, 1], que vale exactamente 1."""
    x = np.linspace(0.0, 1.0, 11)        # 11 nodos -> 10 intervalos (par, valido para Simpson)
    y = 3.0 * x ** 2

    I_simpson = my_math.my_simpson(x, y)
    I_trapecio = my_math.my_trapecio(x, y)

    # Simpson integra polinomios de grado <= 3 de forma exacta
    assert abs(I_simpson[-1] - 1.0) < 1e-12
    # El trapecio tiene error: h^2 / 12 * (f'(1) - f'(0)) = 0.01 / 12 * 6 = 0.005
    assert abs(I_trapecio[-1] - 1.005) < 1e-12
    # Nuestro trapecio coincide con el de scipy
    assert_allclose(my_math.integracion_scipy(x, y), I_trapecio, atol=1e-12)
    # Las versiones acumuladas empiezan en 0; Simpson solo da los nodos pares
    assert I_trapecio[0] == 0.0 and I_simpson[0] == 0.0
    assert len(I_trapecio) == 11 and len(I_simpson) == 6


# ---------------- Apartado 4: interpolacion ----------------

def test_interpolacion():
    """Tabla de la recta y = 2 x + 1: la interpolacion lineal debe ser exacta entre nodos."""
    x_tab = np.array([0.0, 1.0, 2.0, 3.0])
    y_tab = 2.0 * x_tab + 1.0
    x = np.array([0.0, 0.5, 1.5, 2.25, 3.0])
    y_exacta = 2.0 * x + 1.0

    assert_allclose(my_math.my_interpolacion_vandermonde(x_tab, y_tab, x), y_exacta, atol=1e-12)
    assert_allclose(my_math.my_interpolacion_lagrange(x_tab, y_tab, x), y_exacta, atol=1e-12)
    assert_allclose(my_math.interpolacion_numpy(x_tab, y_tab, x), y_exacta, atol=1e-12)


# ---------------- Apartado 5: derivacion ----------------

def test_derivacion():
    """Recta f = 3 t + 2 (derivada 3) y parabola f = t^2 (derivada 2 t)."""
    t = np.linspace(0.0, 4.0, 9)

    # Recta: todas las formulas son exactas
    f = 3.0 * t + 2.0
    assert_allclose(my_math.my_3ptos_centrales(t, f), 3.0, atol=1e-12)
    assert abs(my_math.my_adelantada(t, f) - 3.0) < 1e-12
    assert abs(my_math.my_retrasada(t, f) - 3.0) < 1e-12
    assert_allclose(my_math.derivacion(t, f), 3.0, atol=1e-12)

    # Parabola: las formulas de 2.o orden son exactas, las de 1.er orden no
    f = t ** 2
    assert_allclose(my_math.my_3ptos_centrales(t, f), 2.0 * t[1:-1], atol=1e-12)
    assert_allclose(my_math.my_3ptos_adelantados(t, f), 2.0 * t[:-2], atol=1e-12)
    assert_allclose(my_math.my_3ptos_retrasados(t, f), 2.0 * t[2:], atol=1e-12)
    assert abs(my_math.my_adelantada(t, f) - 0.0) > 0.1     # error O(h) visible en el extremo


# ---------------- Apartado 6: ecuaciones no lineales ----------------

def test_raices():
    """f(x) = x^2 - 4 tiene una raiz en x = 2."""
    def f(x):
        return x ** 2 - 4.0

    assert abs(my_math.my_newton(f, 1.5) - 2.0) < 1e-9
    assert abs(my_math.my_biseccion(f, 0.0, 3.0) - 2.0) < 1e-9
    assert abs(my_math.ecuacion_no_lineal_scipy(f, 1.5) - 2.0) < 1e-9


# ---------------- Protecciones del codigo ----------------

def test_protecciones():
    """Los casos peligrosos deben dar un aviso (ValueError) en vez de un resultado falso."""
    # Pivoteo parcial: matriz singular (la fila 2 es el doble de la 1)
    A_singular = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert lanza_error(my_math.my_gauss, A_singular, np.array([1.0, 2.0]))

    # Jacobi y Gauss-Seidel: un 0 en la diagonal
    A_diag0 = np.array([[0.0, 1.0], [1.0, 1.0]])
    assert lanza_error(my_math.my_jacobi, A_diag0, np.array([1.0, 2.0]))
    assert lanza_error(my_math.my_gauss_seidel, A_diag0, np.array([1.0, 2.0]))

    # Simpson con numero par de nodos (intervalos impares)
    x_par = np.linspace(0.0, 1.0, 10)
    assert lanza_error(my_math.my_simpson, x_par, x_par ** 2)

    # Interpolacion con nodos repetidos (dividiria por cero)
    assert lanza_error(my_math.my_interpolacion_lagrange,
                       np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0]), np.array([0.5]))

    # Comparar signos: biseccion sin cambio de signo en [a, b]
    def sin_raiz(x):
        return x ** 2 + 1.0
    assert lanza_error(my_math.my_biseccion, sin_raiz, -1.0, 1.0)

    # Newton con derivada nula en el punto inicial (minimo de la parabola en x = 1)
    def plana(x):
        return (x - 1.0) ** 2 + 1.0
    assert lanza_error(my_math.my_newton, plana, 1.0)


def test_tolerancia_realista():
    """Pedir tol = 1e-16 (mas precision de la que tiene float64) no debe colgar el programa."""
    def f(x):
        return x ** 2 - 2.0

    raiz = np.sqrt(2.0)
    assert abs(my_math.my_newton(f, 1.0, tol=1e-16) - raiz) < 1e-12
    assert abs(my_math.my_biseccion(f, 0.0, 2.0, tol=1e-16) - raiz) < 1e-12


def run_all_tests():
    """Ejecuta todas las pruebas en orden e imprime [PASS] por cada una."""
    pruebas = (test_sistemas_lineales, test_regresion, test_integracion,
               test_interpolacion, test_derivacion, test_raices,
               test_protecciones, test_tolerancia_realista)
    for prueba in pruebas:
        prueba()
        print(f"[PASS] {prueba.__name__}")
    print(f"\nLas {len(pruebas)} pruebas de my_math.py han pasado correctamente.")


if __name__ == "__main__":
    run_all_tests()
