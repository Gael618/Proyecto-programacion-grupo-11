# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: my_math.py
# Metodos numericos genericos: caseros (my_...) y de librerias (numpy/scipy).
# Aqui no hay datos fisicos ni graficas, solo matematicas reutilizables.
# Sin recursion, sin tensores 3D y con bucles clasicos donde el algoritmo es secuencial.
# ****************************************************************************

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import newton

# Epsilon de maquina de float64 (~2.22e-16): la resolucion minima de los numeros.
# Ninguna tolerancia de parada debe ser menor que esto, o el bucle no terminaria.
EPS = np.finfo(float).eps


# ----------------------------------------------------------------------------
# APARTADO 1: SISTEMAS DE ECUACIONES LINEALES  A x = b
# ----------------------------------------------------------------------------

def my_gauss(A, b):
    """Eliminacion de Gauss con pivoteo parcial y sustitucion regresiva.

    Parametros: A (matriz n x n), b (vector n). Devuelve el vector solucion x.
    Lanza ValueError si aparece un pivote casi nulo (matriz singular)."""
    # Copias en float64: no modificamos los arrays que nos pasa el usuario
    A = np.asarray(A, dtype=float).copy()
    b = np.asarray(b, dtype=float).copy()
    n = len(b)

    # 1) Eliminacion hacia delante: hacemos ceros debajo de la diagonal.
    #    En la columna i restamos a cada fila k > i un multiplo de la fila i
    #    para anular A[k, i]. Asi la matriz queda triangular superior.
    #    (Mismo esquema que Gauss de week6: cada fila se opera ENTERA, sin
    #    recorrer sus elementos uno a uno.)
    for i in range(n):
        # Pivoteo parcial: fila (de la i hacia abajo) con mayor |valor| en la
        # columna i. argmax da la posicion dentro de A[i:, i]; por eso se suma i.
        # (Evita dividir por numeros pequenos que amplifican el error de redondeo.)
        p = i + np.argmax(np.abs(A[i:, i]))
        # Intercambio de filas i y p (en A y en b, para mantener el sistema)
        if p != i:
            A[[i, p], :] = A[[p, i], :]
            b[i], b[p] = b[p], b[i]

        # Tras el pivoteo, el pivote A[i, i] debe ser no nulo
        if abs(A[i, i]) < 1e-12:
            raise ValueError("Matriz singular o mal condicionada")

        # Eliminacion: a la fila k le restamos la fila i multiplicada
        for k in range(i + 1, n):
            multiplicador = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - multiplicador * A[i, :]
            b[k] = b[k] - multiplicador * b[i]

    # 2) Sustitucion regresiva: despejamos desde la ultima incognita hacia la primera.
    #    np.dot hace de golpe la suma de A[i, j] * x[j] para las j > i.
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def my_jacobi(A, b, tol=1e-10, max_iter=500):
    """Metodo de Jacobi. Descomponemos A = D + R (D diagonal, R resto):
    x(k+1) = (b - R x(k)) / D. Converge si A es diagonalmente dominante.

    Devuelve (x, iteraciones). Lanza ValueError si hay un 0 en la diagonal
    y RuntimeError si no converge en max_iter iteraciones."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)

    D = np.diag(A).copy()                 # vector con los elementos de la diagonal
    if np.any(np.abs(D) < 1e-12):
        raise ValueError("Hay un elemento nulo en la diagonal: Jacobi no se puede aplicar")
    R = A - np.diag(D)                    # resto de la matriz (sin diagonal)

    x = np.zeros(n)                       # estimacion inicial x(0) = 0
    k = 0
    error = np.inf
    tol_efectiva = tol
    while error > tol_efectiva:
        if k >= max_iter:
            raise RuntimeError("my_jacobi no converge en max_iter iteraciones")
        # Todas las componentes se calculan con los valores ANTERIORES x(k)
        x_nuevo = (b - R @ x) / D
        error = np.linalg.norm(x_nuevo - x)   # cambio entre iteraciones
        x = x_nuevo
        k = k + 1
        # La tolerancia nunca baja de la resolucion de float64 a la escala de x
        # (con x ~ 2e4 kg, cambios menores que ~1e-11 kg no se pueden representar)
        tol_efectiva = max(tol, 10.0 * EPS * max(1.0, np.linalg.norm(x)))
    return x, k


def my_gauss_seidel(A, b, tol=1e-10, max_iter=500):
    """Metodo de Gauss-Seidel. Igual que Jacobi, pero cada componente usa ya
    los valores NUEVOS calculados en la misma iteracion (converge mas rapido).

    Devuelve (x, iteraciones). Lanza ValueError si hay un 0 en la diagonal
    y RuntimeError si no converge en max_iter iteraciones."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)

    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Hay un elemento nulo en la diagonal: Gauss-Seidel no se puede aplicar")

    x = np.zeros(n)
    k = 0
    error = np.inf
    tol_efectiva = tol
    while error > tol_efectiva:
        if k >= max_iter:
            raise RuntimeError("my_gauss_seidel no converge en max_iter iteraciones")
        x_anterior = x.copy()
        # Fila i: A[i,i] x_i = b_i - sum_{j < i} A[i,j] x_j - sum_{j > i} A[i,j] x_j
        # (como Gauss_Seidel de week9). Las filas van en orden porque cada una
        # usa los valores que acaban de calcular las anteriores.
        for i in range(n):
            suma_nuevos = np.dot(A[i, :i], x[:i])           # j < i: ya actualizados
            suma_viejos = np.dot(A[i, i + 1:], x[i + 1:])   # j > i: de la iteracion anterior
            x[i] = (b[i] - suma_nuevos - suma_viejos) / A[i, i]
        error = np.linalg.norm(x - x_anterior)
        k = k + 1
        # Igual que en Jacobi: tolerancia no inferior a la resolucion de float64
        tol_efectiva = max(tol, 10.0 * EPS * max(1.0, np.linalg.norm(x)))
    return x, k


def gauss_numpy(A, b):
    """Gauss de libreria: numpy.linalg.solve (LAPACK, eliminacion con pivoteo)."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A, b)


def lu_scipy(A, b):
    """Factorizacion LU de libreria: A = P L U, y resolucion por sustitucion."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return lu_solve(lu_factor(A), b)


# ----------------------------------------------------------------------------
# APARTADO 2: REGRESION LINEAL (minimos cuadrados)
# ----------------------------------------------------------------------------

def my_regresion(x, y):
    """Ajuste y = theta1 * x + theta0 por minimos cuadrados.

    Ecuaciones normales: (X^T X) theta = X^T y, con X = [x, 1] (columnas).
    Resolvemos el sistema 2x2 con my_gauss (sin invertir matrices).
    Devuelve el array [pendiente, ordenada]."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    X = np.zeros((n, 2))       # primera columna: x_i ; segunda columna: 1
    X[:, 0] = x
    X[:, 1] = 1.0

    XtX = X.T @ X              # matriz 2x2 de las ecuaciones normales
    Xty = X.T @ y              # vector 2
    return my_gauss(XtX, Xty)  # [pendiente, ordenada]


def regresion_numpy(x, y):
    """Minimos cuadrados con numpy (polyfit de grado 1)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.polyfit(x, y, 1)            # [pendiente, ordenada]


def r2(x, y, theta):
    """Coeficiente de determinacion R^2 = 1 - SS_res / SS_tot (1 = ajuste perfecto)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_ajuste = np.polyval(theta, x)
    ss_res = np.sum((y - y_ajuste) ** 2)     # error que deja la recta
    ss_tot = np.sum((y - np.mean(y)) ** 2)   # variabilidad total de y
    return float(1 - ss_res / ss_tot)


# ----------------------------------------------------------------------------
# APARTADO 3: INTEGRACION NUMERICA (acumulada)
# ----------------------------------------------------------------------------

def my_trapecio(x, y):
    """Trapecio acumulado: la integral en x_k es la suma de las areas de los
    trapecios I_k = sum_{i<k} (x_{i+1} - x_i) * (y_i + y_{i+1}) / 2.
    Devuelve len(x) valores: la integral desde x_0 hasta CADA nodo (empieza en 0)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    areas = np.diff(x) * (y[:-1] + y[1:]) / 2     # area de cada trapecio
    return np.concatenate(([0.0], np.cumsum(areas)))


def my_simpson(x, y):
    """Simpson acumulado. Cada parabola cubre 2 intervalos de igual paso dx:
    area = dx/3 * (y_i + 4 y_{i+1} + y_{i+2}). Por eso el numero de intervalos
    debe ser PAR (numero impar de nodos).
    Devuelve la integral en los nodos pares x_0, x_2, x_4, ... (empieza en 0).
    Lanza ValueError si el numero de nodos es par o el paso no es uniforme."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    if n < 3 or n % 2 == 0:
        raise ValueError("my_simpson necesita un numero impar de nodos (intervalos pares)")
    dx = x[1] - x[0]
    if dx <= 0 or not np.allclose(np.diff(x), dx):
        raise ValueError("my_simpson necesita nodos equiespaciados y crecientes")

    # Parabolas: (0,1,2), (2,3,4), ... con slicing basico
    areas = dx / 3 * (y[0:-2:2] + 4 * y[1:-1:2] + y[2::2])
    return np.concatenate(([0.0], np.cumsum(areas)))


def integracion_scipy(x, y):
    """Trapecio acumulado de libreria (scipy.integrate.cumulative_trapezoid)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return cumulative_trapezoid(y, x, initial=0)


# ----------------------------------------------------------------------------
# APARTADO 4: INTERPOLACION LINEAL 1D A TROZOS (una recta entre cada 2 nodos)
# ----------------------------------------------------------------------------

def _validar_nodos(x_tab):
    """Comprueba que hay al menos 2 nodos y que x_tab es estrictamente creciente.
    Asi se descartan nodos repetidos (que dividirian por cero) y tablas desordenadas.
    Devuelve x_tab como array float."""
    x_tab = np.asarray(x_tab, dtype=float)
    if len(x_tab) < 2:
        raise ValueError("Hacen falta al menos 2 nodos para formar un tramo")
    if not np.all(np.diff(x_tab) > 0):
        raise ValueError("Los nodos x_tab deben ser estrictamente crecientes (sin repetidos)")
    return x_tab


def _tramo_de_cada_punto(x_tab, x):
    """Indice del tramo [x_tab[i], x_tab[i+1]] en el que cae cada punto de x.

    np.searchsorted(x_tab, x, side="right") dice en que posicion habria que
    insertar cada x para que la tabla siguiera ordenada; restando 1 obtenemos el
    nodo de la izquierda, es decir, el tramo. Se hace para todos los puntos a la
    vez, sin recorrerlos. np.clip mete x = x_tab[-1] (ultimo nodo) en el ultimo
    tramo y evita indices fuera de la tabla (esos puntos se ponen luego a NaN)."""
    n_tramos = len(x_tab) - 1
    return np.clip(np.searchsorted(x_tab, x, side="right") - 1, 0, n_tramos - 1)


def my_interpolacion_vandermonde(x_tab, y_tab, x):
    """Interpolacion lineal por tramos con Vandermonde.

    En cada tramo [x_i, x_{i+1}] buscamos la recta y = c0 + c1 x que pasa por
    los dos nodos. Eso es el sistema 2x2  [1 x_i; 1 x_{i+1}] (c0, c1) = (y_i, y_{i+1}),
    que resolvemos con my_gauss (Vandermonde, como en week7). Hay un sistema por
    TRAMO de la tabla, no por dato; despues todos los puntos se evaluan a la vez.

    Parametros: x_tab, y_tab (nodos de la tabla, x_tab estrictamente creciente),
    x (array de puntos donde queremos evaluar).
    IMPORTANTE: se espera que x este dentro de [x_tab[0], x_tab[-1]].
    Fuera de ese rango no se extrapola y el resultado es NaN.
    Devuelve un array de la misma longitud que x."""
    x_tab = _validar_nodos(x_tab)
    y_tab = np.asarray(y_tab, dtype=float)
    x = np.asarray(x, dtype=float)
    n_tramos = len(x_tab) - 1

    # 1) Coeficientes de la recta de cada tramo: fila i = (c0, c1) del tramo i.
    #    El bucle es sobre los tramos de la tabla (6 en el apartado 4), porque
    #    cada tramo es un sistema 2x2 distinto que resolvemos con my_gauss.
    coef = np.zeros((n_tramos, 2))
    for i in range(n_tramos):
        V = np.array([[1.0, x_tab[i]],
                      [1.0, x_tab[i + 1]]])
        coef[i, :] = my_gauss(V, y_tab[i:i + 2])   # coef[i, 0] ordenada, coef[i, 1] pendiente

    # 2) Evaluacion vectorizada: cada punto usa la recta de su tramo
    tramo = _tramo_de_cada_punto(x_tab, x)
    resultado = coef[tramo, 0] + coef[tramo, 1] * x

    # Sin extrapolacion: los puntos fuera de la tabla valen NaN
    resultado[(x < x_tab[0]) | (x > x_tab[-1])] = np.nan
    return resultado


def my_interpolacion_lagrange(x_tab, y_tab, x):
    """Interpolacion lineal por tramos con la formula de Lagrange de grado 1.

    En cada tramo: y = y_i (x - x_{i+1}) / (x_i - x_{i+1}) + y_{i+1} (x - x_i) / (x_{i+1} - x_i)
    Cada termino vale y_i (o y_{i+1}) en su nodo y 0 en el otro: la recta pasa
    por los dos (polinomio de Lagrange de grado 1, como en week10).
    Sin bucles: se localiza el tramo de cada punto y se evaluan todos a la vez.

    Parametros y devolucion: igual que my_interpolacion_vandermonde.
    IMPORTANTE: se espera que x este dentro de [x_tab[0], x_tab[-1]] (si no, NaN)."""
    x_tab = _validar_nodos(x_tab)
    y_tab = np.asarray(y_tab, dtype=float)
    x = np.asarray(x, dtype=float)

    # Nodos izquierdo (x0, y0) y derecho (x1, y1) del tramo de cada punto
    tramo = _tramo_de_cada_punto(x_tab, x)
    x0 = x_tab[tramo]
    x1 = x_tab[tramo + 1]
    y0 = y_tab[tramo]
    y1 = y_tab[tramo + 1]

    resultado = y0 * (x - x1) / (x0 - x1) + y1 * (x - x0) / (x1 - x0)

    # Sin extrapolacion: los puntos fuera de la tabla valen NaN
    resultado[(x < x_tab[0]) | (x > x_tab[-1])] = np.nan
    return resultado


def interpolacion_numpy(x_tab, y_tab, x):
    """Interpolacion lineal de libreria (numpy.interp)."""
    x_tab = _validar_nodos(x_tab)
    y_tab = np.asarray(y_tab, dtype=float)
    x = np.asarray(x, dtype=float)
    return np.interp(x, x_tab, y_tab)


# ----------------------------------------------------------------------------
# APARTADO 5: DERIVACION NUMERICA (vectorizada con slicing, sin bucles)
# ----------------------------------------------------------------------------

def my_3ptos_centrales(t, f):
    """Diferencia central: f'(t_i) = (f_{i+1} - f_{i-1}) / (t_{i+1} - t_{i-1}).
    Solo en los puntos interiores i = 1..n-2 (devuelve n-2 valores). Error O(h^2)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    return (f[2:] - f[:-2]) / (t[2:] - t[:-2])


def my_adelantada(t, f):
    """Diferencia adelantada de 1er orden en el PRIMER punto:
    f'(t_0) = (f_1 - f_0) / (t_1 - t_0).
    Mira hacia delante (usa el punto 0 y el siguiente) porque antes de t_0 no
    hay datos. Devuelve un numero. Error O(h)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    return (f[1] - f[0]) / (t[1] - t[0])


def my_retrasada(t, f):
    """Diferencia retrasada de 1er orden en el ULTIMO punto:
    f'(t_N) = (f_N - f_{N-1}) / (t_N - t_{N-1}).
    Mira hacia atras (usa el ultimo punto y el anterior) porque despues de t_N
    no hay datos. Devuelve un numero. Error O(h)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    return (f[-1] - f[-2]) / (t[-1] - t[-2])


# Alternativas de 2.o orden para los extremos (solo para comparar)
def my_3ptos_adelantados(t, f):
    """Adelantada de 2.o orden: f'(t_i) = (-3 f_i + 4 f_{i+1} - f_{i+2}) / (2h).
    Usa el punto i y los dos siguientes. Valor asociado a t[:-2]. Devuelve n-2 valores.
    Supone paso h uniforme (h = t_1 - t_0)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    h = t[1] - t[0]
    return (-3 * f[:-2] + 4 * f[1:-1] - f[2:]) / (2 * h)


def my_3ptos_retrasados(t, f):
    """Retrasada de 2.o orden: f'(t_i) = (3 f_i - 4 f_{i-1} + f_{i-2}) / (2h).
    Usa el punto i y los dos anteriores. Valor asociado a t[2:]. Devuelve n-2 valores.
    Supone paso h uniforme (h = t_1 - t_0)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    h = t[1] - t[0]
    return (3 * f[2:] - 4 * f[1:-1] + f[:-2]) / (2 * h)


def derivacion(t, f):
    """Derivada de libreria: numpy.gradient con diferencias centrales en el
    interior y de 1.er orden en los extremos (edge_order=1). Devuelve len(t) valores."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    return np.gradient(f, t, edge_order=1)


# ----------------------------------------------------------------------------
# APARTADO 6: CEROS DE FUNCIONES  f(x) = 0
# ----------------------------------------------------------------------------

def my_newton(f, x, tol=1e-10, max_iter=100):
    """Newton-Raphson: x_{k+1} = x_k - f(x_k) / f'(x_k).

    La derivada se aproxima con diferencias centrales:
    f'(x) ~ (f(x+h) - f(x-h)) / (2h), con h escalado a |x| para no perder
    cifras por cancelacion.
    Parada: |paso| menor que la tolerancia efectiva.
    Lanza ValueError si la derivada es casi nula y RuntimeError si no converge."""
    x = float(x)
    for k in range(max_iter):
        # Paso h acorde a la escala de x (evita cancelacion al restar f(x+h) - f(x-h))
        h = 1e-6 * max(1.0, abs(x))
        df = (f(x + h) - f(x - h)) / (2 * h)
        if abs(df) < 1e-12:
            raise ValueError("Derivada casi nula: Newton no puede continuar")

        dx = f(x) / df
        x = x - dx

        # Tolerancia que nunca es menor que la resolucion de float64 en la escala de x
        tol_efectiva = max(tol, 10.0 * EPS * max(1.0, abs(x)))
        if abs(dx) < tol_efectiva:
            return x
    raise RuntimeError("my_newton no converge en max_iter iteraciones")


def my_biseccion(f, a, b, tol=1e-10, max_iter=200):
    """Biseccion: si f(a) y f(b) tienen signos opuestos, hay raiz en [a, b].
    En cada paso se parte por el punto medio m y se conserva la mitad donde
    f cambia de signo. El intervalo se reduce a la mitad en cada iteracion.

    Los signos se comparan directamente (no con f(a)*f(m), que puede dar 0 por
    underflow). Lanza ValueError si no hay cambio de signo y RuntimeError si
    no converge."""
    fa = f(a)
    fb = f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if (fa < 0) == (fb < 0):
        raise ValueError("Biseccion: f(a) y f(b) tienen el mismo signo, no hay raiz segura")

    for k in range(max_iter):
        m = (a + b) / 2
        # Semiamplitud del intervalo frente a la tolerancia efectiva
        tol_efectiva = max(tol, 10.0 * EPS * max(1.0, abs(m)))
        if abs(b - a) / 2 < tol_efectiva:
            return m

        fm = f(m)
        if fm == 0:
            return m
        # Cambio de signo entre a y m: la raiz esta en [a, m]; si no, en [m, b]
        if (fa < 0) != (fm < 0):
            b = m
        else:
            a = m
            fa = fm
    raise RuntimeError("my_biseccion no converge en max_iter iteraciones")


def ecuacion_no_lineal_scipy(f, x0):
    """Version de libreria (scipy.optimize.newton, como en week9)."""
    return newton(f, x0)
