"""Pruebas rápidas de las fórmulas y del integrador: python -m pytest -q"""
import numpy as np
import pytest

import modelo as m
import simulador as sim


def test_barrera_sin_inclinacion():
    du_mas, du_menos = m.barreras(0.0)
    assert du_mas == pytest.approx(2.0) and du_menos == pytest.approx(2.0)


def test_barrera_asintotica():
    s = 0.999
    assert m.barreras(s * m.F_C)[0] == pytest.approx(m.barrera_asintotica(s), rel=1e-2)


def test_stratonovich_limites():
    assert m.v_stratonovich(0.0, 0.3) == pytest.approx(0.0, abs=1e-12)
    # theta pequeño: Kramers
    assert m.v_stratonovich(2.0, 0.08) == pytest.approx(m.kramers(2.0, 0.08)["v"], rel=0.05)
    # f >> f_c, theta -> 0: v = sqrt(f^2 - f_c^2)
    assert m.v_stratonovich(20.0, 0.05) == pytest.approx(np.sqrt(400 - m.F_C ** 2), rel=2e-2)


def test_tau_exacto_tiende_a_kramers():
    for f in (0.0, 3.0):
        th = m.barreras(f)[0] / 25
        assert m.tau_exacto(f, th) == pytest.approx(m.kramers(f, th)["tau"], rel=0.05)


def test_simulacion_velocidad_vs_stratonovich():
    f, th, dt, n = 3.0, 0.3, 1e-3, 200
    x0 = np.full(n, m.extremos(f)[0])
    tr = sim.trayectorias(x0, f, th, dt, 100_000, 100_000, 7)
    v = (tr[-1] - tr[0]) / 100.0
    assert abs(v.mean() - m.v_stratonovich(f, th)) < 4 * v.std() / np.sqrt(n) + 0.01


def test_reproducible():
    a = sim.primer_paso(0.0, 0.0, 0.5, 1e-3, 50, 1e4, 11)[0]
    b = sim.primer_paso(0.0, 0.0, 0.5, 1e-3, 50, 1e4, 11)[0]
    assert np.array_equal(a, b)


def test_boltzmann_normalizada_y_gaussiana():
    xs = np.linspace(-0.5, 0.5, 20001)
    for th in (0.05, 0.5, 3.0):
        assert np.trapezoid(m.boltzmann_pozo(xs, th), xs) == pytest.approx(1.0, rel=1e-6)
    # theta pequeño: varianza -> theta/(4 pi^2)
    assert m.varianza_boltzmann(0.01) == pytest.approx(m.varianza_armonica(0.01), rel=0.02)


def test_semillas_vecinas_independientes():
    # semillas s y s+1 no deben dar secuencias desplazadas ni correlacionadas
    a = sim.trayectorias(np.zeros(200), 0.0, 1.0, 1e-3, 2, 1, 100)
    b = sim.trayectorias(np.zeros(200), 0.0, 1.0, 1e-3, 2, 1, 101)
    da, db = np.diff(a, axis=0).ravel(), np.diff(b, axis=0).ravel()
    assert abs(np.corrcoef(da, db)[0, 1]) < 0.15
    assert abs(np.corrcoef(a[1], b[2] - b[1])[0, 1]) < 0.25
