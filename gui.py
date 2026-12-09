# ****************************************************************************
# SONDA A MARTE (Ares-I) - Modulo: gui.py
# Dashboard interactivo en UNA sola ventana de matplotlib (matplotlib.widgets):
#   - RadioButtons: menu lateral para cambiar entre los 6 apartados.
#   - Slider: solo en el apartado 6, controla v_target y recalcula t_crit.
#   - ax.text: resultado numerico e interpretacion fisica dentro de la grafica.
# ****************************************************************************

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
from my_physics import (V_sensor, P_sensor, t_vuelo, v_vuelo,
                        apartado1, apartado2, apartado3, apartado4, apartado5, apartado6)

NOMBRES = ["1. Sistema lineal", "2. Regresión", "3. Integración",
           "4. Interpolación", "5. Derivación", "6. Ecuación no lineal"]

# Posicion de la leyenda de cada vista (indice = apartado) para que no tape datos
# ni el cuadro de texto. En la vista 6 se coloca a mano (ver vista6).
LOC_LEYENDA = ["center right", "lower right", "lower right",
               "center right", "lower center", "upper right"]
# Vista 6: esquina superior derecha de la leyenda en el 72 % de la altura de los ejes.
# Asi queda por encima de v_target maximo (1000 m/s) y por debajo de la curva v(t).
ANCLA_LEYENDA = [None, None, None, None, None, (1.0, 0.72)]


def cuadro(ax, x, y, texto):
    """Display numerico: texto dentro de la grafica (x, y en fraccion de los ejes)."""
    ax.text(x, y, texto, transform=ax.transAxes, fontsize=8, family="monospace",
            va="top", bbox=dict(facecolor="lightyellow", edgecolor="gray"))


# ---------------- Una funcion de dibujo por apartado ----------------

def vista1(ax):
    """Dibuja las masas de los 3 tanques con los 5 metodos, barras agrupadas con desplazamiento."""
    soluciones, texto = apartado1()
    metodos = ["my_gauss", "my_jacobi", "my_gauss_seidel", "gauss (numpy)", "LU (scipy)"]
    colores = ["tab:blue", "tab:orange", "tab:green", "black", "tab:red"]
    ancho = 0.16
    posiciones = np.arange(3)
    # Cada metodo se dibuja con un pequeno desplazamiento en x para que las barras no se tapen
    for k in range(len(metodos)):
        desplazamiento = (k - 2) * ancho
        ax.bar(posiciones + desplazamiento, soluciones[metodos[k]], ancho,
               color=colores[k], alpha=0.85, label=metodos[k])
    ax.set_xticks(posiciones)
    ax.set_xticklabels(["Tanque 1", "Tanque 2", "Tanque 3"])
    ax.set(title="Apartado 1: Balance de masas de propelente",
           ylabel="Masa m [kg]", ylim=(0, 60000))
    cuadro(ax, 0.02, 0.98, texto)


def vista2(ax):
    """Dibuja los datos de calibracion del Pitot y las dos rectas ajustadas."""
    theta_my, theta_np, texto = apartado2()
    ax.plot(V_sensor, P_sensor, "ko", label="Datos de calibración")
    ax.plot(V_sensor, theta_my[0] * V_sensor + theta_my[1], "-", lw=3, label="my_regresion")
    ax.plot(V_sensor, theta_np[0] * V_sensor + theta_np[1], "--", lw=2, label="regresion numpy")
    ax.set(title="Apartado 2: Calibración del sensor de presión dinámica",
           xlabel="Voltaje V [V]", ylabel="Presión P [kPa]")
    cuadro(ax, 0.02, 0.98, texto)


def vista3(ax):
    """Dibuja la altitud reconstruida con trapecio propio, Simpson y trapecio de scipy."""
    h, texto = apartado3()
    ax.plot(t_vuelo, h["Trapecio"] / 1000, lw=3, label="my_trapecio")
    ax.plot(t_vuelo[::2], h["Simpson"] / 1000, "o", ms=3, label="my_simpson (nodos pares)")
    ax.plot(t_vuelo, h["Trapecio scipy"] / 1000, "--", label="Trapecio scipy")
    ax.set(title="Apartado 3: Altitud reconstruida integrando v(t)",
           xlabel="Tiempo t [s]", ylabel="Altitud h [km]")
    cuadro(ax, 0.02, 0.75, texto)


def vista4(ax):
    """Dibuja la densidad atmosferica interpolada con los tres metodos."""
    h, _ = apartado3()                              # la altitud del apartado 3 alimenta al 4
    rho, texto = apartado4(h["Trapecio"])
    ax.plot(t_vuelo, rho["my_vandermonde"], "-", lw=3, label="my_vandermonde")
    ax.plot(t_vuelo, rho["my_lagrange"], "--", lw=2, label="my_lagrange")
    ax.plot(t_vuelo, rho["numpy.interp"], ":", lw=2, label="numpy.interp")
    ax.set(title="Apartado 4: Densidad atmosférica ρ(t)",
           xlabel="Tiempo t [s]", ylabel="Densidad ρ [kg/m³]")
    cuadro(ax, 0.33, 0.97, texto)


def vista5(ax):
    """Dibuja la aceleracion estructural con diferencias finitas propias y np.gradient,
    y en los extremos la comparacion con las formulas de 3 puntos (2.o orden)."""
    a_my, a_np, a_ext2, texto = apartado5()
    ax.plot(t_vuelo, a_my, "-", lw=3, label="my (diferencias finitas)")
    ax.plot(t_vuelo, a_np, "--", lw=2, label="numpy.gradient")
    # Triangulos huecos: se ve que quedan algo por debajo del inicio/fin de la curva
    # (5.644 frente a 5.777 m/s^2), que es el error de la formula de 1.er orden
    ax.plot([t_vuelo[0], t_vuelo[-1]], a_ext2, "^", ms=9, mfc="none", mec="tab:green", mew=2,
            label="extremos 3 ptos (2.o orden)")
    ax.plot(t_vuelo[a_my.argmax()], a_my.max(), "ro", label="a_max")
    ax.set(title="Apartado 5: Aceleración estructural a(t) = dv/dt",
           xlabel="Tiempo t [s]", ylabel="Aceleración a [m/s²]", ylim=(0, 48))
    cuadro(ax, 0.02, 0.98, texto)


def vista6(ax, v_target):
    """Dibuja v(t), la linea v_target y los tres instantes criticos calculados."""
    sol, texto = apartado6(v_target)
    ax.plot(t_vuelo, v_vuelo, lw=2, label="v(t)")
    ax.axhline(v_target, color="gray", ls="--", label="v_target")
    # Tres marcadores distintos (tamano y forma) para que se distingan aunque coincidan
    ax.plot(sol["my_newton"], v_target, "o", ms=16, mfc="none", mec="red", mew=2,
            label=f"my_newton: {sol['my_newton']:.4f} s")
    ax.plot(sol["my_biseccion"], v_target, "s", ms=8, color="tab:blue",
            label=f"my_biseccion: {sol['my_biseccion']:.4f} s")
    ax.plot(sol["scipy newton"], v_target, "+", ms=6, mew=2, color="black",
            label=f"scipy newton: {sol['scipy newton']:.4f} s")
    ax.set(title="Apartado 6: Instante crítico, f(t) = v(t) - v_target = 0",
           xlabel="Tiempo t [s]", ylabel="Velocidad v [m/s]")
    cuadro(ax, 0.02, 0.98, texto)


# ---------------- Ventana interactiva ----------------

def dashboard():
    """Crea la ventana unica con RadioButtons, Slider y dibuja la vista seleccionada."""
    fig, ax = plt.subplots(figsize=(12, 7))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("Ares-I: Panel de Control de Telemetría")
    plt.subplots_adjust(left=0.30, bottom=0.20)

    radio = RadioButtons(plt.axes([0.02, 0.40, 0.19, 0.35]), NOMBRES)
    ax_slider = plt.axes([0.30, 0.06, 0.55, 0.03])
    slider = Slider(ax_slider, "v_target [m/s]", 300, 1000, valinit=340)
    vistas = [vista1, vista2, vista3, vista4, vista5]

    def dibujar(_=None):
        """Limpia los ejes y dibuja el apartado elegido (se llama al pulsar o al mover el slider)."""
        i = NOMBRES.index(radio.value_selected)
        ax.clear()
        ax_slider.set_visible(i == 5)               # el slider solo existe en el apartado 6
        slider.set_active(i == 5)
        if i == 5:
            vista6(ax, slider.val)
        else:
            vistas[i](ax)
        ax.grid(True, alpha=0.4)
        ax.legend(loc=LOC_LEYENDA[i], bbox_to_anchor=ANCLA_LEYENDA[i], fontsize=8)
        fig.canvas.draw_idle()

    radio.on_clicked(dibujar)
    slider.on_changed(dibujar)
    dibujar()
    plt.show()
