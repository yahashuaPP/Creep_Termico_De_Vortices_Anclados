"""
Experimentos numéricos. Cada uno guarda un .npz en datos/ con sus parámetros,
para que figuras.py no tenga que volver a simular.

Uso:
    python experimentos.py boltzmann
    python experimentos.py todo            # todos, en orden
    python experimentos.py todo --rapido   # versión corta para probar que todo corre
"""
import argparse
import os
import time

import numpy as np

import modelo as m
import simulador as sim

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del proyecto
DATOS = os.path.join(RAIZ, "datos")
DT = 1e-3            # paso por defecto; justificado por el experimento 'dt'


def guardar(nombre, **datos):
    os.makedirs(DATOS, exist_ok=True)
    ruta = os.path.join(DATOS, nombre + ".npz")
    np.savez(ruta, **datos)
    print(f"  -> {ruta}")


def media_tau(tau, cens):
    """Media y error estándar de tau. Avisa si hubo trayectorias censuradas."""
    if cens.any():
        print(f"  ! {cens.sum()} trayectorias no escaparon antes de t_max (sesgo hacia abajo)")
    return tau.mean(), tau.std(ddof=1) / np.sqrt(tau.size)


# ------------------------------------------------------------------ A ----
def exp_boltzmann(rapido, semilla=1):
    """
    F = 0: histograma de x mód a frente a la densidad exacta
    exp[cos(2 pi x)/theta]/I0(1/theta), y varianza medida frente a la exacta y
    a la gaussiana theta/(4 pi^2) del fondo del pozo.
    """
    print("[A] Validación de Boltzmann (f = 0)")
    thetas = np.array([0.05, 0.2, 0.5, 1.0])
    n_tray = 64 if rapido else 256
    n_pasos = 200_000 if rapido else 2_000_000
    nb = 80
    bordes = np.linspace(-0.5, 0.5, nb + 1)
    centros = 0.5 * (bordes[1:] + bordes[:-1])
    ancho = bordes[1] - bordes[0]
    hist, chi2, var_sim, var_ex, var_arm = [], [], [], [], []
    for th in thetas:
        c = sim.histograma_plegado(np.zeros(n_tray), 0.0, th, DT, n_pasos, 20_000,
                                   bordes, semilla)
        n_tot = c.sum()
        # probabilidad exacta por bin, integrando la densidad dentro de cada bin
        sub = np.linspace(-0.5, 0.5, nb * 50 + 1)
        dens = m.boltzmann_pozo(sub, th)
        p_bin = np.array([np.trapezoid(dens[k * 50:(k + 1) * 50 + 1], sub[k * 50:(k + 1) * 50 + 1])
                          for k in range(nb)])
        esperado = p_bin * n_tot
        ok = esperado > 5
        # Las muestras están correlacionadas en el tiempo: este chi2 sirve para
        # comparar, no como prueba estadística estricta.
        chi2.append(np.sum((c[ok] - esperado[ok]) ** 2 / esperado[ok]) / ok.sum())
        hist.append(c / (n_tot * ancho))
        # varianza desde el histograma, con corrección de Sheppard (-ancho^2/12)
        var_sim.append(np.sum(c * centros ** 2) / n_tot - ancho ** 2 / 12)
        var_ex.append(m.varianza_boltzmann(th))
        var_arm.append(m.varianza_armonica(th))
        print(f"  theta={th}: chi2_red={chi2[-1]:.2f}  <x^2> sim={var_sim[-1]:.5f}  "
              f"exacta={var_ex[-1]:.5f}  gaussiana={var_arm[-1]:.5f}")
    # Sesgo de Euler-Maruyama en la varianza estacionaria: para un pozo armónico
    # de rigidez k = 4 pi^2 el método da var * 1/(1 - k dt/2), o sea O(dt).
    th0, dts = 0.2, np.array([2e-3, 1e-3, 5e-4, 2.5e-4])
    var_dt = []
    for dt in dts:
        c = sim.histograma_plegado(np.zeros(n_tray), 0.0, th0, dt, int(n_pasos * DT / dt),
                                   int(20.0 / dt), bordes, semilla + 7)
        var_dt.append(np.sum(c * centros ** 2) / c.sum() - ancho ** 2 / 12)
        pred = m.varianza_boltzmann(th0) / (1 - 4 * np.pi ** 2 * dt / 2)
        print(f"  theta={th0}, dt={dt:.1e}: <x^2> sim={var_dt[-1]:.5f}  "
              f"exacta/(1-k dt/2)={pred:.5f}")
    guardar("boltzmann", thetas=thetas, theta_dt=th0, dts=dts, var_dt=np.array(var_dt), centros=centros, hist=np.array(hist),
            chi2_red=np.array(chi2), var_sim=np.array(var_sim), var_exacta=np.array(var_ex),
            var_armonica=np.array(var_arm), dt=DT, n_tray=n_tray, n_pasos=n_pasos,
            semilla=semilla)


# ------------------------------------------------------------------ B ----
def exp_dt(rapido, semilla=2):
    """Convergencia en dt: <tau> debe tender al valor exacto al reducir dt."""
    print("[B] Convergencia en dt (f = 0, theta = 0.3)")
    f, th = 0.0, 0.3
    dts = np.array([8e-3, 4e-3, 2e-3, 1e-3, 5e-4])
    n_tray = 500 if rapido else 4000
    x_min, _ = m.extremos(f)
    t_max = 100 * m.tau_exacto(f, th)
    medias, errores = [], []
    for k, dt in enumerate(dts):
        # semilla distinta por punto: los errores de puntos distintos son independientes
        tau, _, cens = sim.primer_paso(x_min, f, th, dt, n_tray, t_max, semilla * 1000 + k)
        mu, err = media_tau(tau, cens)
        medias.append(mu)
        errores.append(err)
        print(f"  dt={dt:.0e}: <tau> = {mu:.2f} ± {err:.2f}")
    print(f"  exacto = {m.tau_exacto(f, th):.2f}, Kramers = {m.kramers(f, th)['tau']:.2f}")
    guardar("dt", f=f, theta=th, dts=dts, tau=np.array(medias), err=np.array(errores),
            tau_exacto=m.tau_exacto(f, th), tau_kramers=m.kramers(f, th)["tau"],
            n_tray=n_tray, semilla=semilla)


# ------------------------------------------------------------------ C ----
def exp_escape(rapido, semilla=3):
    """Figura (i): <tau> frente a 1/theta para varias f."""
    print("[C] Tiempos de escape (Arrhenius)")
    fs = np.array([0.0, 2.0, 4.0])
    razones = np.linspace(2.0, 9.0, 5 if rapido else 8)   # dU_+/theta
    n_tray = 200 if rapido else 1000
    filas = []
    k = 0
    for f in fs:
        du, _ = m.barreras(f)
        x_min, _ = m.extremos(f)
        for r in razones:
            k += 1
            th = du / r
            t_ex = m.tau_exacto(f, th)
            t0 = time.time()
            tau, direc, cens = sim.primer_paso(x_min, f, th, DT, n_tray, 50 * t_ex,
                                               semilla * 1000 + k)
            mu, err = media_tau(tau, cens)
            filas.append((f, th, mu, err, m.kramers(f, th)["tau"], t_ex, np.mean(direc == 1)))
            print(f"  f={f} dU/theta={r:.1f}: <tau>={mu:.4g} ± {err:.2g}  "
                  f"exacto={t_ex:.4g}  Kramers={filas[-1][4]:.4g}  ({time.time() - t0:.1f} s)")
    filas = np.array(filas)
    guardar("escape", f=filas[:, 0], theta=filas[:, 1], tau=filas[:, 2], err=filas[:, 3],
            tau_kramers=filas[:, 4], tau_exacto=filas[:, 5], frac_adelante=filas[:, 6],
            dt=DT, n_tray=n_tray, semilla=semilla)


# ------------------------------------------------------------------ D ----
def exp_velocidad(rapido, semilla=4):
    """Figura (ii): <v> frente a f para varias theta."""
    print("[D] Velocidad media de creep")
    thetas = np.array([0.1, 0.3, 1.0])
    fs = np.linspace(0.0, 1.5 * m.F_C, 13 if rapido else 25)
    n_tray = 64 if rapido else 256
    t_total = 100.0 if rapido else 500.0
    t_quema = 5.0
    n_pasos = int(t_total / DT)
    filas = []
    k = 0
    for th in thetas:
        for f in fs:
            k += 1
            x0 = np.full(n_tray, m.extremos(f)[0] if f < m.F_C else 0.0)
            # termalizar y luego medir el desplazamiento
            sem = semilla * 1000 + 2 * k
            xq = sim.trayectorias(x0, f, th, DT, int(t_quema / DT), int(t_quema / DT), sem)[-1]
            tr = sim.trayectorias(xq.copy(), f, th, DT, n_pasos, n_pasos, sem + 1)
            v = (tr[-1] - tr[0]) / t_total
            v_k = m.kramers(f, th)["v"] if f < m.F_C else np.nan
            filas.append((th, f, v.mean(), v.std(ddof=1) / np.sqrt(n_tray),
                          m.v_stratonovich(f, th), v_k))
        print(f"  theta={th}: listo")
    filas = np.array(filas)
    guardar("velocidad", theta=filas[:, 0], f=filas[:, 1], v=filas[:, 2], err=filas[:, 3],
            v_strat=filas[:, 4], v_kramers=filas[:, 5], dt=DT, n_tray=n_tray,
            t_total=t_total, semilla=semilla)


# ------------------------------------------------------------------ E ----
def exp_barrera(rapido, semilla=5):
    """
    Figura (iii): barrera efectiva = pendiente de ln<tau> vs 1/theta,
    para s = F/Fc acercándose al desanclaje.
    """
    print("[E] Barrera cerca del desanclaje")
    ss = np.array([0.5, 0.7, 0.9, 0.95] if rapido else [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])
    razones = np.array([4.0, 5.5, 7.0] if rapido else [4.0, 5.0, 6.0, 7.0, 8.0])
    n_tray = 200 if rapido else 600
    du_sim, du_err, du_ex_pend, du_exacta = [], [], [], []
    k = 0
    for s in ss:
        f = s * m.F_C
        du, _ = m.barreras(f)
        x_min, _ = m.extremos(f)
        inv_th, ln_tau, peso, ln_tau_ex = [], [], [], []
        for r in razones:
            k += 1
            th = du / r
            t_ex = m.tau_exacto(f, th)
            tau, _, cens = sim.primer_paso(x_min, f, th, DT, n_tray, 50 * t_ex, semilla * 1000 + k)
            mu, err = media_tau(tau, cens)
            inv_th.append(1 / th)
            ln_tau.append(np.log(mu))
            peso.append(mu / err)             # 1/sigma de ln<tau>
            ln_tau_ex.append(np.log(t_ex))
        (pend, _), cov = np.polyfit(inv_th, ln_tau, 1, w=peso, cov="unscaled")
        du_sim.append(pend)
        du_err.append(np.sqrt(cov[0, 0]))
        du_ex_pend.append(np.polyfit(inv_th, ln_tau_ex, 1)[0])
        du_exacta.append(du)
        print(f"  s={s}: dU sim = {pend:.4g} ± {du_err[-1]:.2g}, "
              f"pendiente exacta = {du_ex_pend[-1]:.4g}, dU = {du:.4g}")
    guardar("barrera", s=ss, du_sim=np.array(du_sim), du_err=np.array(du_err),
            du_pendiente_exacta=np.array(du_ex_pend), du_exacta=np.array(du_exacta),
            razones=razones, dt=DT, n_tray=n_tray, semilla=semilla)


# ------------------------------------------------------------------ F ----
def exp_trayectoria(rapido, semilla=6):
    """Unas pocas trayectorias x(t): el vórtice salta de pozo en pozo hacia afuera."""
    print("[F] Trayectorias individuales x(t)")
    f, th = 3.0, 0.15
    t_total, cada = 300.0, 20
    n_pasos = int(t_total / DT)
    x0 = np.full(5, m.extremos(f)[0])
    tr = sim.trayectorias(x0, f, th, DT, n_pasos, cada, semilla)
    t = np.arange(tr.shape[0]) * cada * DT
    print(f"  dU/theta = {m.barreras(f)[0] / th:.2f}, saltos medios = "
          f"{np.mean(np.round(tr[-1] - tr[0])):.1f} en t = {t_total}")
    guardar("trayectoria", t=t, x=tr, f=f, theta=th, dt=DT, semilla=semilla)


EXPERIMENTOS = dict(boltzmann=exp_boltzmann, dt=exp_dt, escape=exp_escape,
                    velocidad=exp_velocidad, barrera=exp_barrera, trayectoria=exp_trayectoria)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experimento", choices=list(EXPERIMENTOS) + ["todo"])
    p.add_argument("--rapido", action="store_true", help="menos trayectorias y tiempos cortos")
    a = p.parse_args()
    lista = EXPERIMENTOS.values() if a.experimento == "todo" else [EXPERIMENTOS[a.experimento]]
    t0 = time.time()
    for fn in lista:
        fn(a.rapido)
    print(f"Tiempo total: {time.time() - t0:.0f} s")
