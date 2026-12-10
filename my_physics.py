# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: my_physics.py
# Datos del enunciado (propuesta 6) y aplicacion de los metodos de my_math.py
# a cada apartado. Cada apartadoN() devuelve sus resultados y un texto con el
# resultado numerico, metricas de comparacion (unidades SI) e interpretacion
# fisica (lo muestra gui.py).
# ****************************************************************************

from numpy import array, linspace, exp, log, clip, concatenate, argmax
from numpy.linalg import norm
from my_math import (my_gauss, my_jacobi, my_gauss_seidel, gauss_numpy, lu_scipy,
                     my_regresion, regresion_numpy, r2,
                     my_trapecio, my_simpson, integracion_scipy,
                     my_interpolacion_vandermonde, my_interpolacion_lagrange, interpolacion_numpy,
                     my_3ptos_centrales, my_adelantada, my_retrasada,
                     my_3ptos_adelantados, my_3ptos_retrasados, derivacion,
                     my_newton, my_biseccion, ecuacion_no_lineal_scipy)


# ============================================================================
# DATOS DE PARTIDA (enunciado, seccion 1.2)
# Todos los arrays se fuerzan a float64 (dtype=float) para aritmetica uniforme.
# ============================================================================

# Balance de masas de propelente (sistema lineal A x = b, x = [m1, m2, m3] en kg)
#   E1: m1 + m2 + m3 = 50000   (masa total)
#   E2: m1 + m2 - m3 = 15000   (tanques 1+2 superan al 3 en 15000 kg)
#   E3: m1 - 2 m2    = 0       (m1 es el doble de m2)
A_masas = array([[1, 1,  1],
                 [1, 1, -1],
                 [1, -2, 0]], dtype=float)
b_masas = array([50000, 15000, 0], dtype=float)

# Calibracion del sensor de presion dinamica (Pitot)
V_sensor = array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8], dtype=float)           # [V]
P_sensor = array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3], dtype=float)    # [kPa]

# Modelo atmosferico simplificado (altitud [m] vs densidad [kg/m^3])
altitudes_tab = array([0, 5000, 10000, 15000, 20000, 25000, 30000], dtype=float)
densidades_tab = array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018], dtype=float)


# Telemetria de vuelo
def v(t):
    """Velocidad teorica del cohete [m/s] (modelo logistico del enunciado).
    t en segundos. Es creciente: v(0) ~ 0.6 m/s y v(120) ~ 2263 m/s."""
    return 2500 * (1 / (1 + exp(-0.05 * (t - 60)))) - 118


t_vuelo = linspace(0, 120, 121)     # [s] muestreo a 1 Hz durante 2 min
v_vuelo = v(t_vuelo)                # [m/s]
g0 = 9.81                           # [m/s^2] gravedad estandar, para pasar a unidades de g


# ============================================================================
# APARTADO 1: Balance de masas de propelente
# ============================================================================

# POR QUE HACE FALTA UN SISTEMA EQUIVALENTE:
# La matriz original A tiene un 0 en la diagonal (a33 = 0). Jacobi y
# Gauss-Seidel dividen por los elementos diagonales, y ninguna reordenacion
# de filas consigue una diagonal dominante con esas tres ecuaciones.
#
# SOLUCION: multiplicar por una matriz C invertible (det C = 2 != 0). Las filas
# de C son combinaciones de las ecuaciones originales, asi que C A x = C b tiene
# exactamente la misma solucion que A x = b:
#   fila 1 de C = [1, 1, 1]   ->  E1 + E2 + E3:  3 m1           = 65000
#   fila 2 de C = [0, 0, 1]   ->  E3:            m1 - 2 m2      = 0
#   fila 3 de C = [1, -1, 0]  ->  E1 - E2:       2 m3           = 35000
# El sistema equivalente es  [[3, 0, 0], [1, -2, 0], [0, 0, 2]] x = [65000, 0, 35000]
# Cada diagonal domina a su fila: |3| > 0, |-2| > |1|, |2| > 0. Por tanto
# Jacobi y Gauss-Seidel convergen (criterio de dominancia diagonal estricta).
C = array([[1,  1, 1],
           [0,  0, 1],
           [1, -1, 0]], dtype=float)


def apartado1():
    """Resuelve el balance de masas con los 5 metodos.
    Jacobi y Gauss-Seidel usan el sistema equivalente C A x = C b; los directos
    usan el original. Todos se comparan con el residuo ||A x - b||_2 del original.
    Devuelve (soluciones, texto)."""
    A_it = C @ A_masas        # sistema equivalente (diagonalmente dominante)
    b_it = C @ b_masas

    x_jac, it_jac = my_jacobi(A_it, b_it)
    x_gs, it_gs = my_gauss_seidel(A_it, b_it)

    soluciones = {
        "my_gauss":        my_gauss(A_masas, b_masas),
        "my_jacobi":       x_jac,
        "my_gauss_seidel": x_gs,
        "gauss (numpy)":   gauss_numpy(A_masas, b_masas),
        "LU (scipy)":      lu_scipy(A_masas, b_masas),
    }

    lineas = ["Balance de masas de propelente (masas en kg):"]
    for metodo in soluciones:
        x = soluciones[metodo]
        residuo = norm(A_masas @ x - b_masas)     # ||A x - b||_2 con el sistema original
        linea = (f"{metodo:16s}: m = [{x[0]:.2f}, {x[1]:.2f}, {x[2]:.2f}] kg"
                 f" | residuo = {residuo:.1e}")
        # Solo los metodos iterativos tienen un numero de iteraciones
        if metodo == "my_jacobi":
            linea += f" | {it_jac} iter."
        if metodo == "my_gauss_seidel":
            linea += f" | {it_gs} iter."
        lineas.append(linea)

    m1, m2, m3 = soluciones["my_gauss"]
    lineas.append(f"-> Masa total = {m1 + m2 + m3:.2f} kg (enunciado: 50000 kg)")
    lineas.append(f"   m1 = {m1:.2f} kg = 2 m2 ({2 * m2:.2f} kg): se cumple la relacion del enunciado.")
    lineas.append("   Las tres masas son positivas: reparto fisicamente posible.")
    texto = "\n".join(lineas)
    return soluciones, texto


# ============================================================================
# APARTADO 2: Calibracion del sensor de presion
# ============================================================================

def apartado2():
    """Recta de calibracion P(V) = theta1 * V + theta0 por minimos cuadrados.
    theta = [pendiente, ordenada]. Devuelve (theta_my, theta_np, texto)."""
    theta_my = my_regresion(V_sensor, P_sensor)   # ecuaciones normales con my_gauss
    theta_np = regresion_numpy(V_sensor, P_sensor)  # np.polyfit de grado 1
    R2 = r2(V_sensor, P_sensor, theta_np)
    dif = abs(theta_my - theta_np).max()

    lineas = [f"my_regresion   : P = {theta_my[0]:.4f} V {theta_my[1]:+.4f} kPa",
              f"regresion numpy: P = {theta_np[0]:.4f} V {theta_np[1]:+.4f} kPa",
              f"Dif. max. entre metodos = {dif:.1e} kPa",
              f"R^2 = {R2:.5f}  (1 = ajuste perfecto)",
              f"-> Pendiente = {theta_np[0]:.2f} kPa/V: cada voltio del sensor",
              f"   equivale a {theta_np[0]:.2f} kPa de presion dinamica.",
              f"   Ordenada = {theta_np[1]:.2f} kPa: error de cero pequeno frente a 101 kPa."]
    texto = "\n".join(lineas)
    return theta_my, theta_np, texto


# ============================================================================
# APARTADO 3: Altitud h(t) = integral de v(t) dt
# ============================================================================

def altitud_exacta(t):
    """Primitiva analitica de v(t), solo para medir el error de los metodos numericos.
    Integrando 2500 / (1 + e^{-0.05(t-60)}) se obtiene
    h(t) = 50000 * [ln(1 + e^{0.05(t-60)}) - ln(1 + e^{-3})] - 118 t  [m], con h(0) = 0."""
    return 50000 * (log(1 + exp(0.05 * (t - 60))) - log(1 + exp(-3))) - 118 * t


def apartado3(t=t_vuelo, v_datos=v_vuelo):
    """Altitud h(t) [m] integrando la velocidad v_datos [m/s] con los 3 metodos.
    Simpson solo da valores en los nodos pares (t = 0, 2, 4, ... s).
    Devuelve (h, texto) con h = diccionario de arrays."""
    h = {"Trapecio":       my_trapecio(t, v_datos),
         "Simpson":        my_simpson(t, v_datos),
         "Trapecio scipy": integracion_scipy(t, v_datos)}
    hT = h["Trapecio"]
    hS = h["Simpson"]
    hN = h["Trapecio scipy"]
    h_ex = altitud_exacta(t)

    err_T = abs(hT - h_ex).max()
    err_S = abs(hS - h_ex[::2]).max()      # comparamos solo en los nodos pares
    err_N = abs(hN - h_ex).max()

    lineas = [f"h(120 s) Trapecio        = {hT[-1]:.1f} m",
              f"h(120 s) Simpson         = {hS[-1]:.1f} m",
              f"h(120 s) Trapecio scipy  = {hN[-1]:.1f} m",
              f"h exacta(120 s)          = {h_ex[-1]:.1f} m",
              f"Error max. Trapecio       = {err_T:.2f} m",
              f"Error max. Simpson (pares) = {err_S:.4f} m",
              f"Error max. Trapecio scipy = {err_N:.2f} m",
              f"-> En 2 min asciende {hT[-1] / 1000:.2f} km (en SI: {hT[-1]:.0f} m).",
              "   Supera la linea de Karman (100 km): ya esta en el espacio."]
    texto = "\n".join(lineas)
    return h, texto


# ============================================================================
# APARTADO 4: Densidad atmosferica rho(t) interpolando la tabla en h(t)
# ============================================================================

def apartado4(h, t=t_vuelo):
    """rho(t) [kg/m^3] interpolando la tabla altitud-densidad en cada h(t) con 3 metodos.
    h es el array de altitudes [m] del apartado 3 (por ejemplo h["Trapecio"]).
    Devuelve (rho, texto) con rho = diccionario de arrays."""
    H_MAX = altitudes_tab[-1]              # 30000 m: techo de la tabla
    h_real = array(h, dtype=float)         # copia float64: no tocamos el array original

    # Primer instante en que h supera 30 km, sin recorrer los datos con un bucle:
    # 'fuera' es un array de True/False y argmax devuelve la posicion del PRIMER
    # True (True cuenta como 1, el maximo). h[0] = 0 (despega desde el suelo),
    # asi que ese primer True nunca es el nodo 0 y siempre existe el nodo anterior.
    # Se interpola linealmente entre los dos nodos que rodean a 30 km para
    # estimar el cruce continuo; el primer nodo discreto fuera de tabla es otro dato.
    fuera = h_real > H_MAX
    t_cruce = None
    k_nodo = None
    if fuera.any():
        k_nodo = argmax(fuera)
        fraccion = (H_MAX - h_real[k_nodo - 1]) / (h_real[k_nodo] - h_real[k_nodo - 1])
        t_cruce = t[k_nodo - 1] + fraccion * (t[k_nodo] - t[k_nodo - 1])

    # SATURACION (clip) fisica: la tabla llega solo hasta 30 km. Por encima no hay
    # datos, asi que h se recorta a 30 km y rho se queda en 0.018 kg/m^3.
    # Es una aproximacion conservadora: la densidad real sigue bajando, asi que
    # sobrestimamos rho y, con ella, la presion dinamica q = rho v^2 / 2.
    h_clip = clip(h_real, altitudes_tab[0], H_MAX)

    rho = {"my_vandermonde": my_interpolacion_vandermonde(altitudes_tab, densidades_tab, h_clip),
           "my_lagrange":    my_interpolacion_lagrange(altitudes_tab, densidades_tab, h_clip),
           "numpy.interp":   interpolacion_numpy(altitudes_tab, densidades_tab, h_clip)}
    dif_V = abs(rho["my_vandermonde"] - rho["numpy.interp"]).max()
    dif_L = abs(rho["my_lagrange"] - rho["numpy.interp"]).max()

    lineas = [f"rho(0 s)  = {rho['numpy.interp'][0]:.3f} kg/m^3 (nivel del mar)",
              f"rho(30 s) = {rho['numpy.interp'][30]:.4f} kg/m^3 (h = {h_real[30]:.0f} m)",
              f"Dif. max. Vandermonde-numpy = {dif_V:.1e} kg/m^3",
              f"Dif. max. Lagrange-numpy    = {dif_L:.1e} kg/m^3"]
    if t_cruce is None:
        lineas.append("-> h no supera 30 km en el intervalo estudiado.")
    else:
        lineas.append(f"-> h cruza 30 km hacia t = {t_cruce:.2f} s (interpolado);")
        lineas.append(f"   el primer nodo discreto fuera de la tabla es t = {t[k_nodo]:.0f} s.")
        lineas.append(f"   Desde ese instante rho = {rho['numpy.interp'][k_nodo]:.3f} kg/m^3 (saturado).")
    lineas.append("-> Al subir, el aire se enrarece y baja la carga aerodinamica.")
    lineas.append("   Por encima de 30 km se satura en 0.018 kg/m^3")
    lineas.append("   (aproximacion conservadora: sobrestima rho).")
    texto = "\n".join(lineas)
    return rho, texto


# ============================================================================
# APARTADO 5: Aceleracion estructural a(t) = dv/dt
# ============================================================================

def apartado5(t=t_vuelo, v_datos=v_vuelo):
    """a(t) = dv/dt [m/s^2]: diferencia adelantada en t0 (1.er orden), centrales en el
    interior (2.o orden) y retrasada en tN (1.er orden).
    Devuelve (a_my, a_np, a_ext2, texto), con a_ext2 = [a(t0), a(tN)] calculadas
    con las formulas de 3 puntos (2.o orden) para compararlas en la grafica."""
    a_ini = my_adelantada(t, v_datos)               # 1 valor: a(t0), mira hacia delante
    a_int = my_3ptos_centrales(t, v_datos)          # N-2 valores: puntos interiores
    a_fin = my_retrasada(t, v_datos)                # 1 valor: a(tN), mira hacia atras
    a_my = concatenate(([a_ini], a_int, [a_fin]))
    a_np = derivacion(t, v_datos)                   # np.gradient(..., edge_order=1)

    # Comparacion de los extremos con formulas de 3 puntos (2.o orden)
    a0_3p = my_3ptos_adelantados(t[:3], v_datos[:3])[0]
    aN_3p = my_3ptos_retrasados(t[-3:], v_datos[-3:])[0]
    a_ext2 = array([a0_3p, aN_3p])                  # se dibujan en t0 y tN

    i = argmax(a_my)                                # indice del maximo de aceleracion
    dif = abs(a_my - a_np).max()

    lineas = [f"a(0)   = {a_my[0]:.3f} m/s^2 (1.er orden) | {a0_3p:.3f} (3 ptos, 2.o orden)",
              f"a(120) = {a_my[-1]:.3f} m/s^2 (1.er orden) | {aN_3p:.3f} (3 ptos, 2.o orden)",
              f"a_max  = {a_my[i]:.2f} m/s^2 = {a_my[i] / g0:.2f} g en t = {t[i]:.0f} s",
              f"Dif. max. my_ vs numpy.gradient = {dif:.1e} m/s^2",
              f"-> Maximo empuje neto hacia t = {t[i]:.0f} s, cerca del centro de la subida logistica.",
              f"   {a_my[i] / g0:.2f} g < 4 g: carga estructural aceptable para la sonda."]
    texto = "\n".join(lineas)
    return a_my, a_np, a_ext2, texto


# ============================================================================
# APARTADO 6: Instante critico (por defecto v = 340 m/s, Mach 1)
# ============================================================================

def apartado6(v_target=340.0):
    """Busca t_crit tal que f(t) = v(t) - v_target = 0.
    - Biseccion en [0, 120] s: v es creciente, v(0) ~ 0.6 m/s < v_target y
      v(120) ~ 2263 m/s > v_target  ->  hay cambio de signo y una unica raiz.
    - Newton desde t0 = 30 s: estimacion previa con v(30) ~ 338 m/s, ya
      muy cerca de 340. Tambien converge en todo el rango del slider
      (300 a 1000 m/s) porque v(t) es creciente y sin zonas planas ahi.
    Devuelve (sol, texto) con sol = diccionario de instantes [s]."""

    def f(t):
        """Funcion cuyo cero buscamos: velocidad menos la velocidad objetivo [m/s]."""
        return v(t) - v_target

    sol = {"my_newton":    my_newton(f, 30.0),
           "my_biseccion": my_biseccion(f, 0.0, 120.0),
           "scipy newton": ecuacion_no_lineal_scipy(f, 30.0)}

    lineas = []
    for metodo in sol:
        t_crit = sol[metodo]
        lineas.append(f"{metodo:14s}: t_crit = {t_crit:.6f} s | |f(t)| = {abs(f(t_crit)):.1e} m/s")
    lineas.append(f"-> El cohete alcanza {v_target:.0f} m/s (Mach {v_target / 340:.2f} a nivel del mar)")
    lineas.append(f"   a los {sol['my_newton']:.2f} s del despegue.")
    # Nota fisica: 340 m/s es Mach 1 solo a nivel del mar. En t = 30 s el
    # cohete esta a h ~ 4.1 km, donde T ~ 261 K y a = sqrt(1.4*287*T) ~ 324 m/s.
    # Con a(h) real, Mach 1 se alcanza en t ~ 29.3 s (h ~ 3.9 km, a ~ 325 m/s).
    texto = "\n".join(lineas)
    return sol, texto
