# -*- coding: utf-8 -*-
"""
Rancho Los Álamos: un rancho ficticio de maíz forrajero para la demo pública.

Ningún valor viene de un rancho real. Todo sale de este simulador con una semilla fija: curvas agronómicas sencillas
(el NDVI sube después de la siembra, llega a su máximo en la floración y baja hacia el corte), una temporada de
lluvias de junio a septiembre y ruido. La forma de las tablas es la misma que espera el motor del campo
(granja/datos.py), así que el sistema corre igual que con datos medidos.

Forma del rancho:
  24 lotes, de A1 a F4, en 4 sectores (N1, N2, S1 y S2).
  12 estaciones de muestreo (PM1 a PM12), 3 en cada uno de los 4 lotes centrales (C2, D2, C3 y D3).
  Del 1 de enero al 30 de noviembre de 2026. Siembra a mediados de mayo y corte a mediados de octubre.
  Satélite óptico cada 5 días, radar cada 6, clima diario, riegos de auxilio en el sur y visitas de campo cada 10 días.

  crudos = crudos(semilla)     tablas de origen con las mismas columnas que granja/datos.py
"""
import numpy as np
import pandas as pd

from .catalogo import VAR

NOMBRE = "Rancho Los Álamos (ficticio)"
CORTO = "Rancho Los Álamos"
INICIO, FIN = "2026-01-01", "2026-11-30"
CICLO = ("2026-05-01", "2026-10-31")
SEMILLA = 2026
RECTA = (-0.12, 1.15, 0.08)        # recta ficticia de cobertura contra NDVI: (intercepto, pendiente, error)

COLUMNAS, FILAS = "ABCDEF", (1, 2, 3, 4)
SECTOR = {}
for c in COLUMNAS:
    for f in FILAS:
        SECTOR["%s%d" % (c, f)] = ("N" if f <= 2 else "S") + ("1" if c in "ABC" else "2")
LOTES = sorted(SECTOR)
CENTRALES = ("C2", "D2", "C3", "D3")
ESTACIONES = {lote: tuple("PM%d" % (3 * k + j + 1) for j in range(3)) for k, lote in enumerate(CENTRALES)}


def _logistica(x, centro, ancho):
    return 1.0 / (1.0 + np.exp(-(x - centro) / ancho))


def crudos(semilla=SEMILLA):
    rng = np.random.RandomState(semilla)
    dias = pd.date_range(INICIO, FIN, freq="D")
    fechas = [x.strftime("%Y-%m-%d") for x in dias]
    n = len(dias)
    doy = np.array([x.dayofyear for x in dias], dtype=float)
    mes = np.array([x.month for x in dias])

    # ---------------------------------------------------------------- clima diario
    p_lluvia = np.select([mes <= 4, mes == 5, mes <= 9, mes == 10], [0.04, 0.15, 0.45, 0.22], 0.05)
    llueve = rng.rand(n) < p_lluvia
    lluvia = np.where(llueve, np.round(rng.gamma(1.3, 8.5, n), 1), 0.0)
    lluvia[[37, 205]] = np.nan                                   # dos días sin dato, como en un registro real
    tmax = 26.0 + 4.0 * np.sin(2 * np.pi * (doy - 80) / 365) - 1.8 * llueve + rng.normal(0, 1.0, n)
    tmin = 8.0 + 6.5 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 1.2, n)
    tmin = np.minimum(tmin, tmax - 8)
    et0 = np.clip(4.2 + 1.6 * np.sin(2 * np.pi * (doy - 70) / 365) - 1.2 * llueve + rng.normal(0, 0.4, n), 1.5, 7.5)
    rad = np.clip(19 + 5 * np.sin(2 * np.pi * (doy - 80) / 365) - 5 * llueve + rng.normal(0, 1.5, n), 6, 30)
    clima = pd.DataFrame({"fecha": fechas, "tmax": np.round(tmax, 1), "tmin": np.round(tmin, 1),
                          "gdd_horario": np.round(np.maximum(0, (tmax + tmin) / 2 - 10), 2),
                          "et0_pm": np.round(et0, 2), "lluvia": lluvia, "radiacion_mj_m2": np.round(rad, 1)})
    lluvia0 = np.nan_to_num(lluvia)
    humedad = np.convolve(lluvia0, np.exp(-np.arange(12) / 4.0))[:n]          # agua reciente en el suelo, en mm

    # ---------------------------------------------------------------- cultivo por lote
    t0 = pd.Timestamp(INICIO)
    ciclo = {}
    for lote in LOTES:
        siembra = 130 + {"N1": 0, "N2": 4, "S1": 8, "S2": 11}[SECTOR[lote]] + rng.randint(0, 5)
        ciclo[lote] = {"siembra": siembra, "corte": siembra + rng.randint(148, 158),
                       "pico": rng.uniform(0.80, 0.90), "suelo": rng.uniform(0.15, 0.22),
                       "ritmo": rng.uniform(7.5, 10.0)}

    def ndvi_real(lote, k):
        c = ciclo[lote]
        if k < c["siembra"]:
            return c["suelo"] + 0.03 * np.sin(k / 9.0)
        if k >= c["corte"]:
            return max(c["suelo"] + 0.04, 0.30 - 0.012 * (k - c["corte"]))
        d = k - c["siembra"]
        sube = c["suelo"] + (c["pico"] - c["suelo"]) * _logistica(d, 42, c["ritmo"])
        return sube - 0.30 * _logistica(d, 128, 9)

    # ---------------------------------------------------------------- satélite óptico (cada 5 días)
    s2 = []
    for k in range(3, n, 5):
        nubes = 0.35 if 5 <= mes[k] <= 9 else 0.08
        for lote in LOTES:
            v = float(np.clip(ndvi_real(lote, k) + rng.normal(0, 0.02), 0.05, 0.95))
            agua = min(1.0, humedad[k] / 40.0)
            s2.append({"id": lote, "fecha": fechas[k], "sector": SECTOR[lote],
                       "frac_valida": 1.0 if rng.rand() > nubes else round(float(rng.uniform(0.3, 0.95)), 2),
                       "bandera": bool(rng.rand() < nubes / 2),
                       "ndvi": round(v, 4), "ndre": round(0.62 * v - 0.03 + rng.normal(0, 0.01), 4),
                       "ndmi": round(-0.12 + 0.55 * (v - 0.2) + 0.12 * agua + rng.normal(0, 0.015), 4),
                       "evi": round(0.85 * v - 0.05 + rng.normal(0, 0.01), 4),
                       "savi": round(0.62 * v + 0.02 + rng.normal(0, 0.01), 4),
                       "cire": round(0.2 + 5.2 * (v - 0.15) + rng.normal(0, 0.08), 3),
                       "msi": round(1.45 - 1.05 * v - 0.2 * agua + rng.normal(0, 0.02), 4)})

    # ---------------------------------------------------------------- radar (cada 6 días)
    s1 = []
    for k in range(1, n, 6):
        agua = min(1.0, humedad[k] / 40.0)
        for lote in LOTES:
            b = (ndvi_real(lote, k) - 0.15) / 0.75
            s1.append({"id": lote, "fecha": fechas[k], "orbita": 41 if (k // 6) % 2 == 0 else 78,
                       "vv_db": round(-14.5 + 4.5 * b + 2.0 * agua + rng.normal(0, 0.6), 2),
                       "vh_db": round(-22.0 + 8.0 * b + 1.2 * agua + rng.normal(0, 0.6), 2)})

    # ---------------------------------------------------------------- riegos de auxilio (lotes del sur)
    riegos = []
    for lote in LOTES:
        if SECTOR[lote][0] != "S":
            continue
        area = rng.uniform(30000, 60000)
        c = ciclo[lote]
        for d in (-6, 14, 29):
            k = c["siembra"] + d
            if d > 0 and humedad[k] > 15:               # si ya llovió, no hace falta el riego de auxilio
                continue
            lamina = round(float(rng.uniform(45, 85)), 1)
            riegos.append({"fecha": fechas[k], "lote_medido": lote, "m3": round(lamina * area / 1000.0, 1),
                           "lamina_mm_reportada": lamina})

    # ---------------------------------------------------------------- visitas de campo (cada 10 días)
    etapas, suelos, estres_c = VAR["etapa"].cods, VAR["suelo"].cods, VAR["estres"].cods
    vis, reg, oid = [], [], 0
    for lote, ests in ESTACIONES.items():
        c = ciclo[lote]
        for k in range(c["siembra"] + 35, c["corte"] - 9, 10):
            d = k - c["siembra"]
            for est in ests:
                if rng.rand() < 0.08:                   # una visita que no se hizo
                    continue
                oid += 1
                e = 0 if d < 45 else 1 if d < 70 else 2 if d < 80 else 3
                h7 = float(np.nansum(lluvia[max(0, k - 6):k + 1]))
                su = 0 if h7 > 60 and rng.rand() < 0.3 else 1 if h7 > 20 else 2 if h7 > 5 else 3
                es = 0 if h7 > 5 else int(rng.choice([0, 1, 1, 2]))
                b = {"plagas": float(rng.rand() < (0.35 if d < 60 else 0.15)),
                     "enfermedad_foliar": float(rng.rand() < (0.08 if d < 70 else 0.3)),
                     "encharcamiento": float(su == 0), "acame": float(d > 95 and rng.rand() < 0.08),
                     "clorosis_n": float(rng.rand() < 0.1), "senescencia": float(d > 105 and rng.rand() < 0.6)}
                alt = int(round(15 + 250 * _logistica(d, 55, 11) + rng.normal(0, 8)))
                hoj = float(min(18, 3 + d // 6 + rng.randint(0, 2)))
                cob = round(float(np.clip(0.1 + 0.8 * _logistica(d, 50, 10) + rng.normal(0, 0.05), 0, 1)), 2) \
                    if rng.rand() < 0.35 else np.nan
                vis.append({"objectid": oid, "estacion": est, "fecha": fechas[k], "lote": lote,
                            "sector": SECTOR[lote], "etapa_fenologica": e, "condicion_suelo": su,
                            "estres_hidrico": es, "altura_cm": alt, "n_hojas_collar": hoj, "fgcc_canopeo": cob,
                            "ndvi": round(ndvi_real(lote, k), 3), "lluvia_7d": round(h7, 1), **b})
                sn = {kk: ("si" if x else "no") for kk, x in b.items()}
                reg.append({"objectid": oid, "fecha_obs": fechas[k] + " 10:30:00", "estacion": est, "lote": lote,
                            "etapa_fenologica": etapas[e], "condicion_suelo": suelos[su],
                            "estres_hidrico": estres_c[es], "altura_cm": alt, "n_hojas_collar": hoj,
                            "fgcc_canopeo": cob, **sn})

    # ---------------------------------------------------------------- qué confirma el satélite (ficticio)
    val = pd.DataFrame([
        {"campo": "fgcc_canopeo", "producto": "ndvi", "n": 60, "dentro_del_dia": 0.7, "confirma": True,
         "prueba_que_decide": "dentro del lote y el día"},
        {"campo": "plagas", "producto": "ndvi", "n": 300, "dentro_del_dia": 0.0, "confirma": False,
         "prueba_que_decide": "dentro del lote y el día"},
        {"campo": "condicion_suelo", "producto": "lluvia_7d", "n": 300, "dentro_del_dia": -0.6, "confirma": True,
         "prueba_que_decide": "descontando la temporada"},
        {"campo": "acame", "producto": "vh_cambio_db", "n": 300, "dentro_del_dia": 0.0, "confirma": False,
         "prueba_que_decide": "dentro del lote y el día"}])
    return {"s2": pd.DataFrame(s2), "s1": pd.DataFrame(s1), "clima": clima, "riegos": pd.DataFrame(riegos),
            "visitas": pd.DataFrame(vis), "registros": pd.DataFrame(reg), "validacion": val}
