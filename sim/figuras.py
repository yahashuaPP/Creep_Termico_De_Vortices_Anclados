"""
Figuras a partir de los .npz de datos/. No simula nada.

Uso:
    python figuras.py            # todas las figuras disponibles -> figuras/
    python figuras.py animacion  # además, figuras/animacion.gif del vórtice saltando
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import modelo as m

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del proyecto
DATOS = os.path.join(RAIZ, "datos")
FIGS = os.path.join(RAIZ, "figuras")

# Paleta categórica fija (validada para daltonismo) y tintas neutras
COLORES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
MARCAS = ["o", "s", "^", "D", "v"]
TINTA, TINTA2, REJILLA = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "figure.figsize": (3.4, 2.6),  # ancho de una columna
})


def cargar(nombre):
    ruta = os.path.join(DATOS, nombre + ".npz")
    if not os.path.exists(ruta):
        print(f"  (falta {nombre}.npz: corre 'python experimentos.py {nombre}')")
        return None
    return np.load(ruta)


def guardar(fig, nombre):
    os.makedirs(FIGS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{nombre}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figuras/{nombre}.pdf/.png")


def fig_boltzmann():
    d = cargar("boltzmann")
    if d is None:
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6), width_ratios=[3, 2])
    xs = np.linspace(-0.5, 0.5, 400)
    sel = [k for k, th in enumerate(d["thetas"]) if th >= 0.2]   # el panel izquierdo, legible
    for c, k in enumerate(sel):
        th = d["thetas"][k]
        ax.plot(xs, m.boltzmann_pozo(xs, th), color=COLORES[c], lw=1.2)
        ax.plot(d["centros"][::2], d["hist"][k][::2], MARCAS[c], color=COLORES[c],
                mfc="white", label=fr"$\theta={th:g}$")
    ax.set_xlabel(r"$x$ mód $a$  (en unidades de $a$)")
    ax.set_ylabel(r"$P(x)$")
    ax.legend(title=r"líneas: $e^{\cos 2\pi x/\theta}/I_0(1/\theta)$", title_fontsize=7)
    # Panel derecho: varianza
    tt = np.logspace(np.log10(0.03), 0.1, 200)
    ax2.plot(tt, [m.varianza_boltzmann(t) for t in tt], color=TINTA, lw=1.1, label="exacta")
    ax2.plot(tt, m.varianza_armonica(tt), color=COLORES[1], ls="--", lw=1.1,
             label=r"gaussiana $\theta/4\pi^2$")
    ax2.plot(d["thetas"], d["var_sim"], "o", color=COLORES[0], mfc="white", label="simulación")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$\theta = k_BT/U_0$")
    ax2.set_ylabel(r"$\langle x^2\rangle / a^2$")
    ax2.legend(fontsize=7)
    guardar(fig, "validacion_boltzmann")


def fig_dt():
    d = cargar("dt")
    if d is None:
        return
    fig, ax = plt.subplots()
    ax.errorbar(d["dts"], d["tau"], d["err"], fmt="o", color=COLORES[0], capsize=2,
                label="Euler–Maruyama")
    ax.axhline(float(d["tau_exacto"]), color=TINTA, lw=1, label="exacto (primer paso)")
    ax.axhline(float(d["tau_kramers"]), color=COLORES[1], lw=1, ls="--", label="Kramers")
    ax.set_xscale("log")
    ax.set_xticks(d["dts"], [f"{x:.0e}".replace("e-0", "e-") for x in d["dts"]], fontsize=7)
    ax.minorticks_off()
    ax.set_xlabel(r"$\Delta t$ (unidades de $\gamma a^2/U_0$)")
    ax.set_ylabel(r"$\langle\tau\rangle$  ($\gamma a^2/U_0$)")
    ax.legend()
    guardar(fig, "convergencia_dt")


def fig_arrhenius():
    d = cargar("escape")
    if d is None:
        return
    fs = np.unique(d["f"])
    fig, ejes = plt.subplots(1, len(fs), figsize=(6.8, 2.5), sharey=True)
    for k, (ax, f) in enumerate(zip(ejes, fs)):
        sel = d["f"] == f
        inv = 1 / d["theta"][sel]
        orden = np.argsort(inv)
        ax.plot(inv[orden], np.log(d["tau_exacto"][sel][orden]), color=TINTA, lw=1,
                label="exacto")
        ax.plot(inv[orden], np.log(d["tau_kramers"][sel][orden]), color=COLORES[1], ls="--",
                lw=1.1, label="Kramers")
        ax.errorbar(inv, np.log(d["tau"][sel]), d["err"][sel] / d["tau"][sel], fmt="o",
                    color=COLORES[0], mfc="white", capsize=2, label="simulación")
        ax.set_title(fr"$F/F_c={f / m.F_C:.2f}$", fontsize=8, color=TINTA2)
        ax.set_xlabel(r"$U_0/k_BT$")
    ejes[0].set_ylabel(r"$\ln\left[\langle\tau\rangle\,U_0/\gamma a^2\right]$")
    ejes[0].legend(fontsize=7)
    guardar(fig, "fig1_arrhenius")


def fig_velocidad():
    d = cargar("velocidad")
    if d is None:
        return
    fig, ax = plt.subplots()
    ff = np.linspace(0, d["f"].max(), 300)
    for k, th in enumerate(np.unique(d["theta"])):
        sel = d["theta"] == th
        ax.errorbar(d["f"][sel] / m.F_C, d["v"][sel], d["err"][sel], fmt=MARCAS[k],
                    color=COLORES[k], mfc="white", capsize=2, label=fr"$\theta={th:g}$")
        ax.plot(ff / m.F_C, [m.v_stratonovich(f, th) for f in ff], color=COLORES[k], lw=1.1)
        fk = ff[ff < 0.97 * m.F_C]
        ax.plot(fk / m.F_C, m.kramers(fk, th)["v"], color=COLORES[k], ls="--", lw=1)
    ax.plot(ff / m.F_C, ff, color=TINTA2, lw=0.8, ls=":", label=r"$v=F/\gamma$ (sin anclaje)")
    ax.axvline(1, color="#c2c2c2", lw=0.8)
    ax.set_ylim(-0.2, 1.05 * d["v"].max())
    ax.set_xlabel(r"$F/F_c$")
    ax.set_ylabel(r"$\langle v\rangle$  ($U_0/\gamma a$)")
    ax.legend(title="—— Stratonovich   - - Kramers", title_fontsize=7)
    guardar(fig, "fig2_velocidad")


def fig_barrera():
    d = cargar("barrera")
    if d is None:
        return
    fig, ax = plt.subplots()
    uno_menos_s = np.logspace(-3, np.log10(0.9), 200)
    ax.plot(uno_menos_s, m.barreras((1 - uno_menos_s) * m.F_C)[0], color=TINTA, lw=1.2,
            label=r"$\Delta U$ exacta")
    ax.plot(uno_menos_s, m.barrera_asintotica(1 - uno_menos_s), color=COLORES[1], ls="--",
            lw=1.1, label=r"$\frac{4\sqrt{2}}{3}(1-F/F_c)^{3/2}$")
    ax.errorbar(1 - d["s"], d["du_sim"], d["du_err"], fmt="o", color=COLORES[0], mfc="white",
                capsize=2, label=r"pendiente de $\ln\tau$ vs $1/\theta$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$1-F/F_c$")
    ax.set_ylabel(r"$\Delta U/U_0$")
    ax.legend(fontsize=7)
    guardar(fig, "fig3_barrera")


def fig_trayectoria():
    d = cargar("trayectoria")
    if d is None:
        return
    f, th = float(d["f"]), float(d["theta"])
    fig, (ax0, ax) = plt.subplots(1, 2, figsize=(6.8, 2.6), width_ratios=[1, 3], sharey=True)
    x_min, _ = m.extremos(f)
    lo, hi = np.floor(d["x"].min()) - 0.5, np.ceil(d["x"].max()) + 0.5
    xs = np.linspace(lo, hi, 2000)
    ax0.plot(-np.cos(2 * np.pi * xs) - f * xs, xs, color=TINTA2, lw=1)
    ax0.set_xlabel(r"$U(x)/U_0$")
    ax0.set_ylabel(r"$x/a$ (radial)")
    for n in np.arange(np.ceil(lo - x_min), np.floor(hi - x_min) + 1):
        ax.axhline(x_min + n, color=REJILLA, lw=0.6, zorder=0)
    for k in range(d["x"].shape[1]):
        ax.plot(d["t"], d["x"][:, k], color=COLORES[k], lw=0.8)
    ax.set_xlabel(r"$t$  ($\gamma a^2/U_0$)")
    ax.set_title(fr"$F/F_c={f / m.F_C:.2f}$,  $\Delta U/k_BT={m.barreras(f)[0] / th:.1f}$",
                 fontsize=8, color=TINTA2)
    ax.grid(False)
    guardar(fig, "trayectoria_xt")


def animacion():
    from matplotlib.animation import FuncAnimation, PillowWriter
    d = cargar("trayectoria")
    if d is None:
        return
    f = float(d["f"])
    x = d["x"][:, 0]
    t = d["t"]
    paso = max(1, len(t) // 600)
    x, t = x[::paso], t[::paso]
    fig, ax = plt.subplots(figsize=(5, 2.6))
    xs = np.linspace(x.min() - 1, x.max() + 1, 2000)
    ax.plot(xs, m.potencial(xs, f), color=TINTA2, lw=1)
    punto, = ax.plot([], [], "o", color=COLORES[1], ms=8)
    texto = ax.text(0.02, 0.05, "", transform=ax.transAxes, color=TINTA2)
    ax.set_xlabel(r"$x/a$ (radial)")
    ax.set_ylabel(r"$U/U_0$")
    ax.grid(False)

    def cuadro(i):
        punto.set_data([x[i]], [m.potencial(x[i], f)])
        texto.set_text(f"t = {t[i]:.0f}")
        return punto, texto

    anim = FuncAnimation(fig, cuadro, frames=len(t), interval=30, blit=True)
    os.makedirs(FIGS, exist_ok=True)
    anim.save(os.path.join(FIGS, "animacion.gif"), writer=PillowWriter(fps=30))
    plt.close(fig)
    print("  -> figuras/animacion.gif")


if __name__ == "__main__":
    for fn in (fig_boltzmann, fig_dt, fig_arrhenius, fig_velocidad, fig_barrera, fig_trayectoria):
        fn()
    if "animacion" in sys.argv[1:]:
        animacion()
