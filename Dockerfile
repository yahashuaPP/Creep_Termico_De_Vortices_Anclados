FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/mpl

WORKDIR /proyecto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sim/ sim/
WORKDIR /proyecto/sim
# Por defecto: versión rápida de todos los experimentos y las figuras.
CMD ["sh", "-c", "python experimentos.py todo --rapido && python figuras.py"]
