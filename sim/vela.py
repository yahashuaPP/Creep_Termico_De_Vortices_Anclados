"""
Conexión con el pulsar Vela (PSR J0835-4510): relajación post-glitch por creep.

Idea física
-----------
El desfase de rotación omega = Omega_s - Omega_c entre superfluido y corteza fija la
fuerza de Magnus, así que en nuestro modelo s = F/F_c = omega/omega_cr.
El superfluido pierde momento angular cuando los vórtices se mueven hacia afuera:
    d omega/dt = |Omega_dot| - (2 Omega / r) <v>(omega).
En estado estacionario <v> = r|Omega_dot|/(2 Omega). Tras un glitch el desfase cae y
<v> se relaja con
    tau_r = r / (2 Omega d<v>/d omega).
En régimen de Kramers, <v> ~ exp(-dU/kT), entonces
    tau_r = kT / (|Omega_dot| |d dU/d omega|).
- Alpar et al. (1984) usan una barrera lineal dU = E_p (1 - s):
    tau_nl = kT omega_cr / (E_p |Omega_dot|).
- Nuestro washboard da, exactamente, d dU/ds = -U0 (pi - 2 arcsin s), con E_p = 2 U0
  (barrera a desfase cero):
    tau_r = [kT omega_cr / (E_p |Omega_dot|)] * 2 / (pi - 2 arcsin s_inf).

Uso: python vela.py   (escribe datos/vela.npz y figuras/fig4_vela.pdf|png)

Datos: Vela, 4 glitches 2016-2024, ajustes de creep de
    "Post-glitch Recovery and the Neutron Star Structure: The Vela Pulsar",
    arXiv:2506.02100, Tabla II (tau_nl) y Tabla I (nu, nu_dot).
Son parámetros ajustados publicados, no tiempos de llegada de pulsos.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import modelo as m
from figuras import COLORES, MARCAS, TINTA, TINTA2, guardar  # mismo estilo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIA = 86400.0

# ---------------------------------------------------------------- datos ----
GLITCHES = ["2016 (MJD 57734)", "2019 (MJD 58517)", "2021 (MJD 59417)", "2024 (MJD 60430)"]
NU_DOT = np.array([-1.556383e-11, -1.555659e-11, -1.5550e-11, -1.5530e-11])   # Hz/s
TAU_NL_DIAS = np.array([61.1, 22.3, 212.7, 255.0])                            # días


def factor_washboard(s):
    """tau_r(washboard) / tau_nl(Alpar), a igual kT omega_cr / E_p."""
    return 2.0 / (np.pi - 2.0 * np.arcsin(s))


def pendiente_exacta(s, theta, h=1e-3):
    """theta * d ln<v>/df de la velocidad exacta de Stratonovich (derivada centrada)."""
    f = s * m.F_C
    return theta * (np.log(m.v_stratonovich(f + h, theta)) -
                    np.log(m.v_stratonovich(f - h, theta))) / (2 * h)


def main():
    omega_dot = 2 * np.pi * np.abs(NU_DOT)                 # rad/s^2
    # Lo que los datos fijan directamente (barrera lineal de Alpar):
    x_alpar = omega_dot * TAU_NL_DIAS * DIA                # kT omega_cr / E_p  [rad/s]

    ss = np.linspace(0.0, 0.995, 400)
    # Con nuestra barrera, el mismo tau observado implica kT omega_cr/E_p menor:
    x_wash = x_alpar[:, None] / factor_washboard(ss)[None, :]

    print("Vela: kT*omega_cr/E_p inferido de tau_nl (rad/s)")
    print(f"{'glitch':>18} {'tau_nl [d]':>10} {'Alpar':>10} " +
          " ".join(f"{'s=' + str(s):>9}" for s in (0.5, 0.9, 0.99)))
    for g, t, xa in zip(GLITCHES, TAU_NL_DIAS, x_alpar):
        print(f"{g:>18} {t:>10.1f} {xa:>10.2e} " +
              " ".join(f"{xa / factor_washboard(s):>9.2e}" for s in (0.5, 0.9, 0.99)))

    # Validación: la pendiente d dU/ds del washboard frente a la solución exacta
    s_val = np.linspace(0.05, 0.9, 18)
    thetas = (0.05, 0.1)
    pend = {th: np.array([pendiente_exacta(s, th) for s in s_val]) for th in thetas}

    os.makedirs(os.path.join(RAIZ, "datos"), exist_ok=True)
    np.savez(os.path.join(RAIZ, "datos", "vela.npz"), glitches=GLITCHES, nu_dot=NU_DOT,
             tau_nl_dias=TAU_NL_DIAS, x_alpar=x_alpar, s=ss, x_wash=x_wash, s_val=s_val,
             **{f"pend_theta_{th}": pend[th] for th in thetas})

    # ------------------------------------------------------------ figura ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    # (a) La derivada que entra en tau_r
    ax1.plot(ss, (np.pi - 2 * np.arcsin(ss)) / (2 * np.pi), color=TINTA, lw=1.2,
             label=r"washboard: $(\pi-2\arcsin s)/2\pi$")
    ax1.axhline(1 / np.pi, color=COLORES[1], ls="--", lw=1.1, label=r"barrera lineal (Alpar)")
    for k, th in enumerate(thetas):
        ax1.plot(s_val, pend[th], MARCAS[k], color=COLORES[k + 2 if k else 0], mfc="white",
                 label=fr"exacta (Stratonovich), $\theta={th:g}$")
    ax1.set_xlabel(r"$s = \omega/\omega_{cr} = F/F_c$")
    ax1.set_ylabel(r"$\theta\,\partial\ln\langle v\rangle/\partial f$")
    ax1.set_ylim(0, 0.62)
    ax1.legend(fontsize=6.5, loc="upper right")
    ax1.set_title("(a) respuesta del creep al desfase", fontsize=8, color=TINTA2)

    # (b) Vela
    for k, g in enumerate(GLITCHES):
        ax2.plot(ss, x_wash[k], color=COLORES[k], lw=1.2, label=g)
        ax2.plot([0], [x_alpar[k]], MARCAS[k], color=COLORES[k], mfc="white", clip_on=False)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"desfase estacionario $s_\infty$")
    ax2.set_ylabel(r"$k_BT\,\omega_{cr}/E_p$  (rad/s)")
    ax2.legend(fontsize=6.5, loc="lower left", title="glitch de Vela", title_fontsize=6.5)
    ax2.set_title(r"(b) inferido de $\tau_{nl}$ observado", fontsize=8, color=TINTA2)
    ax2.text(0.98, 0.95, "símbolos: barrera lineal\nlíneas: washboard",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.5, color=TINTA2)
    fig.tight_layout()
    guardar(fig, "fig4_vela")


if __name__ == "__main__":
    main()
