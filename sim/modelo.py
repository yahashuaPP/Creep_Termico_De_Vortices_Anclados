"""
Fórmulas analíticas del modelo (sin aleatoriedad).

Unidades adimensionales:
    x~ = x/a,  t~ = t U0/(gamma a^2),  f = F a/U0,  theta = kT/U0,  s = f/f_c

Potencial:   U~(x) = -cos(2 pi x) - f x
Ecuación:    dx = [-2 pi sin(2 pi x) + f] dt + sqrt(2 theta) dW
Desanclaje:  f_c = 2 pi  (s = 1)
"""
import numpy as np

F_C = 2.0 * np.pi


def fuerza(x, f):
    """-dU/dx en unidades adimensionales."""
    return -2.0 * np.pi * np.sin(2.0 * np.pi * x) + f


def potencial(x, f):
    """U(x)/U0."""
    return -np.cos(2.0 * np.pi * x) - f * x


def _alpha(f):
    s = np.asarray(f, dtype=float) / F_C
    if np.any(np.abs(s) >= 1.0):
        raise ValueError("Para |f| >= f_c = 2*pi no hay pozos (vórtice desanclado).")
    return s, np.arcsin(s)


def extremos(f):
    """Posición del mínimo y del máximo (barrera hacia adelante) dentro de [0, 1)."""
    _, a = _alpha(f)
    return a / (2.0 * np.pi), (np.pi - a) / (2.0 * np.pi)


def barreras(f):
    """Barreras hacia adelante (+) y hacia atrás (-), en unidades de U0."""
    s, a = _alpha(f)
    du_mas = 2.0 * np.cos(a) - s * (np.pi - 2.0 * a)
    du_menos = du_mas + f          # bajar un periodo cuesta f (= 2 pi s)
    return du_mas, du_menos


def barrera_asintotica(s):
    """Cerca del desanclaje: dU ~ (4 sqrt(2)/3) (1 - s)^(3/2)."""
    return 4.0 * np.sqrt(2.0) / 3.0 * (1.0 - np.asarray(s)) ** 1.5


def kramers(f, theta):
    """
    Tasas de Kramers (límite sobreamortiguado), tiempo medio de escape del pozo
    y velocidad media, en unidades adimensionales.
    U''_min = |U''_max| = (2 pi)^2 cos(alpha)  ->  prefactor = 2 pi cos(alpha).
    """
    _, a = _alpha(f)
    du_mas, du_menos = barreras(f)
    pref = 2.0 * np.pi * np.cos(a)
    r_mas = pref * np.exp(-du_mas / theta)
    r_menos = pref * np.exp(-du_menos / theta)
    return dict(r_mas=r_mas, r_menos=r_menos,
                tau=1.0 / (r_mas + r_menos), v=r_mas - r_menos)


def v_stratonovich(f, theta, n=None):
    """
    Velocidad media exacta (solución estacionaria de Fokker-Planck, Stratonovich;
    Risken cap. 11, Reimann Phys. Rep. 361, 57 (2002)), periodo L = 1, D = theta:

        v = (1 - exp(-f/theta)) / I,
        I = (1/theta) int_0^1 dx int_0^1 dy exp{[V(x) - V(x - y)]/theta},
        V(x) = -cos(2 pi x) - f x.

    Límites de control: theta -> 0 da Kramers; sin potencial periódico da v = f.
    Válida también para f >= f_c.
    """
    if n is None:                             # malla más fina cuanto menor es theta
        n = int(np.clip(150 / theta, 1501, 8001))
    x = (np.arange(n) / n)[:, None]           # periódica: promedio simple en x
    y = np.linspace(0.0, 1.0, n)[None, :]
    expo = (-np.cos(2 * np.pi * x) + np.cos(2 * np.pi * (x - y)) - f * y) / theta
    m = expo.max()
    inner = np.trapezoid(np.exp(expo - m), y[0], axis=1)
    log_i = m + np.log(inner.mean()) - np.log(theta)
    # 1 - exp(-f/theta) se calcula con expm1 para no perder precisión cuando f/theta es pequeño
    return -np.expm1(-f / theta) * np.exp(-log_i)


def boltzmann_pozo(x, theta):
    """
    Densidad de Boltzmann exacta con F = 0 para x mód a, en [-1/2, 1/2):
        P(x) = exp[cos(2 pi x)/theta] / I0(1/theta),
    porque Z = int_{-1/2}^{1/2} e^{cos(2 pi x)/theta} dx = I0(1/theta) (Bessel modificada).
    Se usa i0e(z) = e^{-z} I0(z) para no desbordar cuando theta es pequeño.
    Válida para cualquier theta (no requiere barreras altas).
    """
    from scipy.special import i0e
    return np.exp((np.cos(2.0 * np.pi * np.asarray(x)) - 1.0) / theta) / i0e(1.0 / theta)


def varianza_boltzmann(theta):
    """<x^2> exacto de la distribución anterior (x mód a, centrado en el mínimo)."""
    xs = np.linspace(-0.5, 0.5, 20001)
    return np.trapezoid(xs ** 2 * boltzmann_pozo(xs, theta), xs)


def varianza_armonica(theta):
    """Aproximación gaussiana en el fondo del pozo: kT/U''_min = theta a^2/(4 pi^2)."""
    return theta / (4.0 * np.pi ** 2)


def tau_exacto(f, theta, n=40001):
    """
    Tiempo medio de primer paso exacto desde el mínimo x_min hasta x_min +- 1
    (las mismas fronteras absorbentes que usa simulador.primer_paso).

    Resuelve  theta T'' - U'(x) T' = -1,  T(x_min - 1) = T(x_min + 1) = 0:
        e^{-U/theta} T'(y) = [Ibar - I(y)] / theta,   I(y) = int_a^y e^{-U(z)/theta} dz,
        Ibar = int_a^b e^{U/theta} I / int_a^b e^{U/theta}   (impone T(b) = 0),
        T(x_min) = (1/theta) int_a^{x_min} e^{U(y)/theta} [Ibar - I(y)] dy.
    Todo se evalúa en logaritmos para no desbordar cuando dU/theta es grande.
    Es la referencia "sin aproximación" del escape; Kramers es su límite dU >> theta.
    """
    from scipy.special import logsumexp
    x_min, _ = extremos(f)
    a, b = x_min - 1.0, x_min + 1.0
    y = np.linspace(a, b, n)
    h = y[1] - y[0]
    lw = (potencial(y, f) - potencial(x_min, f)) / theta      # log e^{U/theta}
    trozos = np.logaddexp(-lw[1:], -lw[:-1]) + np.log(h / 2)  # trapecio de e^{-U/theta}
    log_i = np.concatenate(([-np.inf], np.logaddexp.accumulate(trozos)))
    log_ibar = logsumexp(lw + log_i) - logsumexp(lw)
    k = (n - 1) // 2                                          # índice de x_min
    l1 = log_ibar + logsumexp(lw[: k + 1]) + np.log(h)
    l2 = logsumexp(lw[: k + 1] + log_i[: k + 1]) + np.log(h)
    return np.exp(l1 - np.log(theta)) * (-np.expm1(l2 - l1))
