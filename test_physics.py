# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: test_physics.py
# Pruebas de los 6 apartados de my_physics.py (funciones, sin clases).
# Con los datos reales del enunciado se comprueba:
#   - que salen los valores esperados (21666.67 kg, 21.1123 kPa/V, 135.84 km,
#     0.018 kg/m^3, 31.24 m/s^2, 30.1037 s),
#   - que los metodos propios coinciden con NumPy / SciPy,
#   - que el resultado tiene sentido fisico (masas positivas, densidad que baja...).
# Uso:  python test_physics.py
# ****************************************************************************

import numpy as np
from numpy.testing import assert_allclose

import my_physics as fis


def test_apartado1_balance_masas():
    """Las masas cumplen las 3 ecuaciones del enunciado y los 5 metodos coinciden."""
    soluciones, _ = fis.apartado1()
    m_esperada = np.array([65000 / 3, 32500 / 3, 17500.0])    # 21666.67, 10833.33, 17500 kg

    for metodo in soluciones:
        assert_allclose(soluciones[metodo], m_esperada, atol=1e-6)

    m1, m2, m3 = soluciones["my_gauss"]
    assert_allclose(fis.A_masas @ soluciones["my_gauss"], fis.b_masas, atol=1e-8)   # A x = b
    assert abs(m1 + m2 + m3 - 50000) < 1e-8      # masa total
    assert abs(m1 - 2 * m2) < 1e-8               # m1 es el doble de m2
    assert m1 > 0 and m2 > 0 and m3 > 0          # reparto fisicamente posible


def test_apartado2_calibracion_pitot():
    """Recta de calibracion P = 21.1123 V - 0.2808 kPa, casi perfecta (R^2 > 0.9999)."""
    theta_my, theta_np, _ = fis.apartado2()

    assert abs(theta_my[0] - 21.1123) < 1e-4     # pendiente [kPa/V]
    assert abs(theta_my[1] - (-0.2808)) < 1e-4   # ordenada [kPa]
    assert_allclose(theta_my, theta_np, atol=1e-10)
    assert fis.r2(fis.V_sensor, fis.P_sensor, theta_my) > 0.9999


def test_apartado3_altitud():
    """La sonda llega a 135.84 km (supera Karman) y Simpson es mas preciso que el trapecio."""
    h, _ = fis.apartado3()
    h_exacta = fis.altitud_exacta(fis.t_vuelo)

    assert abs(h["Trapecio"][-1] / 1000 - 135.84) < 0.01
    assert h["Trapecio"][-1] > 100000                          # por encima de 100 km
    assert_allclose(h["Trapecio"], h["Trapecio scipy"], atol=1e-8)

    error_trapecio = abs(h["Trapecio"] - h_exacta).max()
    error_simpson = abs(h["Simpson"] - h_exacta[::2]).max()    # Simpson: solo nodos pares
    assert error_simpson < error_trapecio
    assert error_trapecio < 3.0          # ~2.13 m
    assert error_simpson < 0.001         # ~0.0003 m


def test_apartado4_densidad():
    """rho empieza en 1.225 kg/m^3, nunca sube y se queda en 0.018 kg/m^3 por encima de 30 km."""
    h, _ = fis.apartado3()
    rho, _ = fis.apartado4(h["Trapecio"])

    assert_allclose(rho["my_vandermonde"], rho["numpy.interp"], atol=1e-12)
    assert_allclose(rho["my_lagrange"], rho["numpy.interp"], atol=1e-12)

    r = rho["numpy.interp"]
    assert abs(r[0] - 1.225) < 1e-3
    assert np.all(np.diff(r) <= 1e-12)                          # la densidad no aumenta con la altura
    assert_allclose(r[h["Trapecio"] > 30000], 0.018, atol=1e-12)   # saturacion por encima de 30 km


def test_apartado5_aceleracion():
    """Aceleracion maxima 31.24 m/s^2 = 3.18 g a los 60 s; coincide con np.gradient."""
    a_my, a_np, a_ext2, _ = fis.apartado5()
    i_max = np.argmax(a_my)

    assert abs(a_my[i_max] - 31.24) < 0.01
    assert fis.t_vuelo[i_max] == 60.0
    assert abs(a_my[i_max] / fis.g0 - 3.18) < 0.01
    assert_allclose(a_my, a_np, atol=1e-10)
    # Extremos: 1.er orden (5.777) frente a 2.o orden (5.644)
    assert abs(a_my[0] - 5.777) < 1e-3 and abs(a_ext2[0] - 5.644) < 1e-3


def test_apartado6_mach1():
    """El cohete alcanza 340 m/s a los 30.1037 s, y los 3 metodos dan el mismo instante."""
    sol, _ = fis.apartado6(340.0)
    t_n = sol["my_newton"]

    assert abs(t_n - 30.1037) < 1e-4
    assert abs(fis.v(t_n) - 340.0) < 1e-6
    assert abs(sol["my_biseccion"] - t_n) < 1e-7
    assert abs(sol["scipy newton"] - t_n) < 1e-7

    # Todo el rango del Slider de la GUI (300 a 1000 m/s) tambien funciona
    for v_target in (300.0, 650.0, 1000.0):
        sol, _ = fis.apartado6(v_target)
        assert abs(fis.v(sol["my_newton"]) - v_target) < 1e-6
        assert abs(sol["my_biseccion"] - sol["my_newton"]) < 1e-7


def run_all_tests():
    """Ejecuta todas las pruebas en orden e imprime [PASS] por cada una."""
    pruebas = (test_apartado1_balance_masas, test_apartado2_calibracion_pitot,
               test_apartado3_altitud, test_apartado4_densidad,
               test_apartado5_aceleracion, test_apartado6_mach1)
    for prueba in pruebas:
        prueba()
        print(f"[PASS] {prueba.__name__}")
    print(f"\nLas {len(pruebas)} pruebas de my_physics.py han pasado correctamente.")


if __name__ == "__main__":
    run_all_tests()
