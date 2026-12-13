# Creep térmico de un vórtice en un potencial washboard

Simulación de Langevin sobreamortiguada (Euler–Maruyama) de un vórtice anclado,
comparada con Kramers, con el tiempo de primer paso exacto y con la velocidad
exacta de Stratonovich.

## Unidades adimensionales
| símbolo | significado |
|---|---|
| x̃ = x/a | posición en periodos de la red de anclaje |
| t̃ = t·U0/(γa²) | tiempo |
| f = Fa/U0 | fuerza de Magnus; desanclaje en f_c = 2π |
| θ = kT/U0 | temperatura |

Ecuación integrada: `dx = [-2π sin(2πx) + f] dt + sqrt(2θ) dW`

## Estructura
```
Creep_Termico_De_Vortices_Anclados/
├── sim/            código
│   ├── modelo.py         fórmulas analíticas (barreras, Kramers, τ exacto, v de Stratonovich, Boltzmann)
│   ├── simulador.py      Euler–Maruyama con Numba (trayectorias, histograma, primer paso)
│   ├── experimentos.py   A boltzmann, B dt, C escape, D velocidad, E barrera, F trayectoria → datos/
│   ├── figuras.py        lee datos/ y escribe figuras/*.pdf|png (+ animacion.gif)
│   ├── vela.py           conexión con el pulsar Vela (4 glitches publicados) → figuras/fig4_vela
│   └── test_modelo.py    pruebas rápidas
├── datos/          resultados .npz (con parámetros y semilla)
├── figuras/        figuras para el informe
├── teoria/         notas de teoría
├── paper/          informe
├── Dockerfile  requirements.txt  README.md
```

## Correr con Docker (desde la carpeta del proyecto)
```powershell
docker build -t creep .
# versión rápida (~20 s) de todo + figuras; los resultados quedan en datos/ y figuras/
docker run --rm -v "${PWD}:/proyecto" creep
# corrida completa (~3 min) + animación
docker run --rm -v "${PWD}:/proyecto" creep sh -c "python experimentos.py todo && python figuras.py animacion"
# un solo experimento
docker run --rm -v "${PWD}:/proyecto" creep python experimentos.py escape
# conexión con Vela
docker run --rm -v "${PWD}:/proyecto" creep python vela.py
# pruebas
docker run --rm creep python -m pytest -q
```
En PowerShell `${PWD}` funciona tal cual; en bash usa `"$PWD"`.
Después de cambiar `requirements.txt` hay que volver a correr `docker build`; para cambios en `sim/` no, porque la carpeta se monta.

## Sin Docker
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd sim
python experimentos.py todo --rapido
python figuras.py
```

## Notas de diseño
- **τ se mide hasta el mínimo vecino** (x_min ± 1), no hasta la cima: así ⟨τ⟩ → 1/(r₊ + r₋) sin el factor 1/2.
- **`tau_exacto`** resuelve la ecuación del tiempo medio de primer paso con esas mismas fronteras: es la referencia sin aproximación. Kramers es su límite cuando ΔU ≫ kT.
- **Reproducibilidad:** cada trayectoria tiene su propio generador sembrado con (semilla, índice), así que el resultado no depende del número de hilos.
- **dt = 1e-3**, justificado por el experimento B (`convergencia_dt`).
