# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: my_physics.py
# Datos del enunciado (propuesta 6) y aplicacion de los metodos de my_math.py
# a cada apartado. Cada apartadoN() devuelve sus resultados y un texto con el
# resultado numerico y su interpretacion fisica (lo muestra gui.py).
# ****************************************************************************

from numpy import array, linspace, exp, log, clip, concatenate, argmax
from numpy.linalg import norm
from my_math import (my_gauss, my_jacobi, my_gauss_seidel, gauss_numpy, lu_scipy,
                     my_regresion, regresion_numpy, r2,
                     my_trapecio, my_simpson, integracion_numpy,
                     my_interpolacion_vandermonde, my_interpolacion_lagrange, interpolacion_numpy,
                     my_3ptos_centrales, my_adelantada, my_retrasada,
                     my_3ptos_adelantados, my_3ptos_retrasados, derivacion,
                     my_newton, my_biseccion, ecuacion_no_lineal_scipy)


# ============================================================================
# DATOS DE PARTIDA (enunciado)
# ============================================================================

# Balance de masas de propelente (sistema lineal A x = b)
#   m1 + m2 + m3 = 50000   (masa total)
#   m1 + m2 - m3 = 15000   (tanques 1+2 superan al 3 en 15000 kg)
#   m1 - 2 m2    = 0       (m1 es el doble de m2)
A_masas = array([[1, 1,  1],
                 [1, 1, -1],
                 [1, -2, 0]], dtype=float)
b_masas = array([50000, 15000, 0], dtype=float)

# Calibracion del sensor de presion dinamica
V_sensor = array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])          # [V]
P_sensor = array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])   # [kPa]

# Modelo atmosferico (Altitud [m] vs Densidad [kg/m^3])
altitudes_tab = array([0, 5000, 10000, 15000, 20000, 25000, 30000], dtype=float)
densidades_tab = array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018])


# Telemetria de vuelo
def v(t):
    """Velocidad teorica del cohete [m/s] (modelo logistico del enunciado)."""
    return 2500 / (1 + exp(-0.05 * (t - 60))) - 118


t_vuelo = linspace(0, 120, 121)     # [s] 1 Hz durante 2 min
v_vuelo = v(t_vuelo)                # [m/s]
g0 = 9.81                           # [m/s^2]


# ============================================================================
# APARTADO 1: Balance de masas de propelente
# ============================================================================

# Jacobi y Gauss-Seidel NO convergen con el sistema original (tiene un 0 en la
# diagonal y ninguna reordenacion lo hace diagonalmente dominante).
# Combinamos ecuaciones (C A x = C b) para obtener un sistema EQUIVALENTE
# diagonalmente dominante:  fila1 = E1+E2+E3,  fila2 = E3,  fila3 = E1-E2
C = array([[1,  1, 1],
           [0,  0, 1],
           [1, -1, 0]], dtype=float)


def apartado1():
    """Resuelve el balance de masas con los 5 metodos (con su residuo A x - b)."""
    A_it, b_it = C @ A_masas, C @ b_masas          # sistema para metodos iterativos

    x_jac, it_jac = my_jacobi(A_it, b_it)
    x_gs, it_gs = my_gauss_seidel(A_it, b_it)

    soluciones = {
        "my_gauss":        my_gauss(A_masas, b_masas),
        "my_jacobi":       x_jac,
        "my_gauss_seidel": x_gs,
        "gauss (numpy)":   gauss_numpy(A_masas, b_masas),
        "LU (scipy)":      lu_scipy(A_masas, b_masas),
    }
    iteraciones = {"my_jacobi": f" ({it_jac} iter.)", "my_gauss_seidel": f" ({it_gs} iter.)"}

    m1, m2, m3 = soluciones["my_gauss"]
    texto = "\n".join(f"{metodo:15s}: m = [{x[0]:.2f}, {x[1]:.2f}, {x[2]:.2f}] kg | "
                      f"residuo = {norm(A_masas @ x - b_masas):.0e}{iteraciones.get(metodo, '')}"
                      for metodo, x in soluciones.items())
    texto += (f"\n-> Suman {m1+m2+m3:.0f} kg, m1 = 2 m2 y todas son positivas:"
              "\n   el reparto es físicamente posible y cumple la estabilidad.")
    return soluciones, texto


# ============================================================================
# APARTADO 2: Calibracion del sensor de presion
# ============================================================================

def apartado2():
    """Recta de calibracion P(V) = theta1 * V + theta0 por minimos cuadrados."""
    theta_my = my_regresion(V_sensor, P_sensor)
    theta_np = regresion_numpy(V_sensor, P_sensor)
    R2 = r2(V_sensor, P_sensor, theta_np)

    texto = (f"my_regresion:    P(V) = {theta_my[0]:.4f} V {theta_my[1]:+.4f} kPa\n"
             f"regresion numpy: P(V) = {theta_np[0]:.4f} V {theta_np[1]:+.4f} kPa\n"
             f"R² = {R2:.5f}\n"
             f"-> Cada voltio equivale a {theta_np[0]:.2f} kPa; el offset de\n"
             f"   {theta_np[1]:.2f} kPa es el error de cero (despreciable).")
    return theta_my, theta_np, texto


# ============================================================================
# APARTADO 3: Altitud h(t) = integral de v(t)
# ============================================================================

def altitud_exacta(t):
    """Primitiva analitica de v(t) (solo para medir el error de los metodos):
    h(t) = 2500/0.05 * [ln(1 + e^{0.05(t-60)}) - ln(1 + e^{-3})] - 118 t"""
    return 50000 * (log(1 + exp(0.05 * (t - 60))) - log(1 + exp(-3))) - 118 * t


def apartado3(t=t_vuelo, v=v_vuelo):
    """Altitud h(t) [m] integrando la velocidad con los 3 metodos.
    Simpson solo da valores en los nodos pares (t = 0, 2, 4, ... s)."""
    h = {"Trapecio":       my_trapecio(t, v),
         "Simpson":        my_simpson(t, v),
         "Trapecio scipy": integracion_numpy(t, v)}
    hT, hS, hN = h["Trapecio"], h["Simpson"], h["Trapecio scipy"]
    h_ex = altitud_exacta(t)

    texto = (f"h(120 s): Trapecio = {hT[-1]:.1f} m | Simpson = {hS[-1]:.1f} m\n"
             f"          Scipy    = {hN[-1]:.1f} m\n"
             f"Error máx.: Trapecio = {abs(hT - h_ex).max():.2f} m | "
             f"Simpson = {abs(hS - h_ex[::2]).max():.4f} m\n"
             f"-> En 2 min sube unos {hT[-1] / 1000:.0f} km: supera la línea de\n"
             "   Kármán (100 km), ya está en el espacio.")
    return h, texto


# ============================================================================
# APARTADO 4: Densidad atmosferica rho(t) interpolando la tabla en h(t)
# ============================================================================

def apartado4(h, t=t_vuelo):
    """rho(t) [kg/m^3] interpolando la tabla en cada h(t) con los 3 metodos.
    h es la altitud del apartado 3. La tabla acaba en 30 km: por encima se
    toma rho = 0.018 (h recortada a 30000 m)."""
    t_30km = t[h > altitudes_tab[-1]][0]             # primer instante fuera de la tabla
    h = clip(h, altitudes_tab[0], altitudes_tab[-1])
    rho = {"my_vandermonde": my_interpolacion_vandermonde(altitudes_tab, densidades_tab, h),
           "my_lagrange":    my_interpolacion_lagrange(altitudes_tab, densidades_tab, h),
           "numpy.interp":   interpolacion_numpy(altitudes_tab, densidades_tab, h)}
    error = abs(rho["my_lagrange"] - rho["numpy.interp"]).max()

    texto = (f"rho(0 s) = {rho['numpy.interp'][0]:.3f} kg/m³ -> rho(30 s) = {rho['numpy.interp'][30]:.3f} kg/m³\n"
             f"Diferencia máx. entre métodos: {error:.1e} kg/m³\n"
             f"-> Al subir el aire es menos denso: baja la carga\n"
             f"   aerodinámica. Desde t = {t_30km:.0f} s (h > 30 km) no hay\n"
             f"   datos en la tabla: rho = 0.018 fija.")
    return rho, texto


# ============================================================================
# APARTADO 5: Aceleracion estructural a(t) = dv/dt
# ============================================================================

def apartado5(t=t_vuelo, v=v_vuelo):
    """a(t) = dv/dt: adelantada en t0, centrales en el interior, retrasada en tN (1er orden en extremos)."""
    a_my = concatenate((my_adelantada(t[:2], v[:2]),     # extremo inicial
                        my_3ptos_centrales(t, v),         # puntos interiores
                        my_retrasada(t[-2:], v[-2:])))    # extremo final
    a_np = derivacion(t, v)

    # Comparacion: extremos con formulas de 3 puntos (2o orden)
    a0_3p = my_3ptos_adelantados(t[:3], v[:3])[0]
    aN_3p = my_3ptos_retrasados(t[-3:], v[-3:])[0]

    i = argmax(a_my)
    texto = (f"a(0)   = {a_my[0]:.3f} m/s² (3 puntos: {a0_3p:.3f})\n"
             f"a(120) = {a_my[-1]:.3f} m/s² (3 puntos: {aN_3p:.3f})\n"
             f"a_max  = {a_my[i]:.2f} m/s² = {a_my[i]/g0:.2f} g en t = {t[i]:.0f} s\n"
             f"Dif. máx. my_ vs numpy = {abs(a_my - a_np).max():.1e} m/s²\n"
             f"-> Máximo empuje neto a mitad del ascenso;\n"
             f"   {a_my[i]/g0:.1f} g es razonable para la carga de pago.")
    return a_my, a_np, texto


# ============================================================================
# APARTADO 6: Instante critico (por defecto v = 340 m/s, Mach 1)
# ============================================================================

def apartado6(v_target=340.0):
    """Busca t_crit tal que f(t) = v(t) - v_target = 0.
    - Biseccion en [0, 120] s: v es creciente, v(0) ~ 0.6 m/s < v_target y
      v(120) ~ 2263 m/s > v_target  ->  hay cambio de signo y una unica raiz.
    - Newton desde t0 = 30 s: estimacion previa con v(30) ~ 338 m/s, ya
      muy cerca de 340. Tambien converge en todo el rango del slider
      (300 a 1000 m/s) porque v(t) es creciente y sin zonas planas ahi."""
    f = lambda t: v(t) - v_target
    sol = {"my_newton":    my_newton(f, 30.0),
           "my_biseccion": my_biseccion(f, 0.0, 120.0),
           "scipy newton": ecuacion_no_lineal_scipy(f, 30.0)}

    texto = "\n".join(f"{k:12s}: t_crit = {t:.6f} s | |f(t)| = {abs(f(t)):.0e} m/s"
                      for k, t in sol.items())
    texto += (f"\n-> El cohete alcanza {v_target:.0f} m/s (Mach {v_target/340:.2f} a nivel"
              f"\n   del mar) a los {sol['my_newton']:.2f} s del despegue.")
    # Nota fisica: 340 m/s es Mach 1 solo a nivel del mar. En t = 30 s el
    # cohete esta a h ~ 4.1 km, donde T ~ 261 K y a = sqrt(1.4*287*T) ~ 324 m/s.
    # Con a(h) real, Mach 1 se alcanza en t ~ 29.3 s (h ~ 3.9 km, a ~ 325 m/s).
    return sol, texto
