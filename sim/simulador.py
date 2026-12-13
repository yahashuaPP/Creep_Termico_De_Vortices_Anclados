"""
Integración de Euler-Maruyama de
    dx = [-2 pi sin(2 pi x) + f] dt + sqrt(2 theta) dW
con Numba, en paralelo sobre trayectorias.

Cada trayectoria tiene su propio generador (splitmix64 + Box-Muller) sembrado
con (semilla, índice), así los resultados son reproducibles sin importar
cuántos hilos use Numba.
"""
import numpy as np
from numba import njit, prange

DOS_PI = 2.0 * np.pi


# ---------------------------------------------------------------- RNG ----
@njit(inline="always")
def _splitmix64(estado):
    estado = (estado + np.uint64(0x9E3779B97F4A7C15))
    z = estado
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return estado, z


@njit(inline="always")
def _uniforme(estado):
    estado, z = _splitmix64(estado)
    # 53 bits -> (0, 1]
    return estado, ((z >> np.uint64(11)) + np.uint64(1)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _par_normal(estado):
    estado, u1 = _uniforme(estado)
    estado, u2 = _uniforme(estado)
    r = np.sqrt(-2.0 * np.log(u1))
    return estado, r * np.cos(DOS_PI * u2), r * np.sin(DOS_PI * u2)


@njit(inline="always")
def _semilla(semilla, i):
    """
    Estado inicial de la trayectoria i: se mezclan (hash) semilla e índice, así
    semillas vecinas (s, s+1) o trayectorias vecinas no comparten secuencias.
    """
    _e, z = _splitmix64(np.uint64(semilla))
    _e, z = _splitmix64(z ^ (np.uint64(i) * np.uint64(0xD1B54A32D192ED03)))
    return z


# ------------------------------------------------------- trayectorias ----
@njit(parallel=True, cache=True)
def trayectorias(x0, f, theta, dt, n_pasos, cada, semilla):
    """
    Integra len(x0) trayectorias durante n_pasos y guarda x cada `cada` pasos.
    Devuelve un arreglo (n_pasos // cada + 1, n_tray). x no se pliega al periodo.
    """
    n = x0.shape[0]
    n_guard = n_pasos // cada + 1
    salida = np.empty((n_guard, n))
    ruido = np.sqrt(2.0 * theta * dt)
    for i in prange(n):
        estado = _semilla(semilla, i)
        x = x0[i]
        salida[0, i] = x
        k = 1
        j = 0
        while j < n_pasos:
            estado, g1, g2 = _par_normal(estado)
            x += (-DOS_PI * np.sin(DOS_PI * x) + f) * dt + ruido * g1
            j += 1
            if j % cada == 0:
                salida[k, i] = x
                k += 1
            if j < n_pasos:
                x += (-DOS_PI * np.sin(DOS_PI * x) + f) * dt + ruido * g2
                j += 1
                if j % cada == 0:
                    salida[k, i] = x
                    k += 1
    return salida


@njit(parallel=True, cache=True)
def histograma_plegado(x0, f, theta, dt, n_pasos, n_quema, bordes, semilla):
    """
    Histograma de x plegado a [-1/2, 1/2) acumulado sobre todos los pasos
    (después de n_quema pasos de termalización). Evita guardar las trayectorias.
    """
    n = x0.shape[0]
    nb = bordes.shape[0] - 1
    lo = bordes[0]
    ancho = (bordes[-1] - bordes[0]) / nb
    cuentas = np.zeros((n, nb))
    ruido = np.sqrt(2.0 * theta * dt)
    for i in prange(n):
        estado = _semilla(semilla, i)
        x = x0[i]
        g_sig = 0.0
        for j in range(n_quema + n_pasos):
            if j % 2 == 0:
                estado, g, g_sig = _par_normal(estado)
            else:
                g = g_sig
            x += (-DOS_PI * np.sin(DOS_PI * x) + f) * dt + ruido * g
            if j >= n_quema:
                xp = x - np.floor(x + 0.5)
                b = int((xp - lo) / ancho)
                if 0 <= b < nb:
                    cuentas[i, b] += 1.0
    return cuentas.sum(axis=0)


# ------------------------------------------------ tiempo de primer paso ----
@njit(parallel=True, cache=True)
def primer_paso(x_min, f, theta, dt, n_tray, t_max, semilla):
    """
    Cada trayectoria sale del mínimo x_min y se detiene al alcanzar uno de los
    mínimos vecinos x_min +- 1 (no la cima: así <tau> -> 1/(r+ + r-), sin el
    factor 1/2 de absorber en la barrera).

    Devuelve (tau, direccion, censurada):
        tau        tiempo de escape (o t_max si no escapó)
        direccion  +1 adelante, -1 atrás, 0 si no escapó
        censurada  True si llegó a t_max sin escapar
    """
    tau = np.empty(n_tray)
    direccion = np.zeros(n_tray, dtype=np.int8)
    censurada = np.zeros(n_tray, dtype=np.bool_)
    ruido = np.sqrt(2.0 * theta * dt)
    n_max = np.int64(t_max / dt)
    for i in prange(n_tray):
        estado = _semilla(semilla, i)
        x = x_min
        j = np.int64(0)
        g_sig = 0.0
        while True:
            if j % 2 == 0:
                estado, g, g_sig = _par_normal(estado)
            else:
                g = g_sig
            x += (-DOS_PI * np.sin(DOS_PI * x) + f) * dt + ruido * g
            j += 1
            if x >= x_min + 1.0:
                direccion[i] = 1
                break
            if x <= x_min - 1.0:
                direccion[i] = -1
                break
            if j >= n_max:
                censurada[i] = True
                break
        tau[i] = j * dt
    return tau, direccion, censurada
