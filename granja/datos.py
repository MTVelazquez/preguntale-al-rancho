# -*- coding: utf-8 -*-
"""
Datos del dominio granja (v11): lee GRANJA_DIR (solo lectura) y arma las tablas derivadas en data/granja/.

GRANJA_DIR es una variable de entorno con la carpeta de datos medidos de un campo. En este repo no hace falta:
el campo es el rancho ficticio de granja/rancho_ficticio.py. Nada de esa carpeta se copia tal cual: se leen solo las columnas que hacen falta y nunca las
que traen nombres de personas (PROHIBIDAS).

Tablas derivadas (CSV, en data/granja/, fuera de git):
  lotes.csv      lote, sector
  s2_lotes.csv   lote, fecha, 7 índices, frac_valida, bandera, valida, sector. `valida` aplica la regla del
                 catálogo: bandera falsa y frac_valida >= FRAC_MIN. El árbol solo usa las escenas válidas.
  s1_lotes.csv   lote, fecha, orbita, vv_db, vh_db
  clima.csv      fecha, lluvia, et0, gdd, tmax, tmin, radiacion
  riegos.csv     lote, fecha, riego_mm, m3. Un renglón por riego del lote medido. Los riegos de un lote que no
                 está en la lista de lotes (un renglón ilegible en la bitácora) se quedan fuera.
  encuesta.csv   una captura por renglón con lo anotado en campo y lo que el satélite, el clima y el balance
                 traían ese día (viene de la tabla conjunta, sin la columna del observador).

Interfaz:
  crudos = leer_crudos()            tablas de origen con las columnas mínimas (dict de DataFrame)
  D = derivar(crudos)               objeto Datos con las tablas derivadas y el calendario
  guardar(D); cargar()              escribir y leer data/granja/
  D, crudos = preparar()            todo lo anterior; reescribe los CSV solo si faltan o son viejos
  crudos_sinteticos(semilla)        tablas inventadas con la misma forma, para pruebas sin datos privados
"""
import os

import numpy as np
import pandas as pd

from .catalogo import FRAC_MIN, VAR, de_grupo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINO = os.path.join(RAIZ, "data", "granja")
OMISION = os.path.join(RAIZ, "data", "campo_medido")

FUENTES = {
    "s2": "datos/procesados/serie_lotes_s2.csv",
    "s1": "datos/procesados/serie_lotes_s1.csv",
    "clima": "datos/clima/clima_diario_combinado.csv",
    "riegos": "datos/bitacora/csv/Riegos_lotes.csv",
    "visitas": "resultados/conjunto/visitas_con_todo.csv",
    "registros": "datos/procesados/registros.csv",
    "validacion": "resultados/conjunto/validacion.csv",
}
S2_VARS = [v.name for v in de_grupo("s2")]
S1_VARS = [v.name for v in de_grupo("s1")]
CLIMA_VARS = [v.name for v in de_grupo("clima")]
ENC_VARS = de_grupo("encuesta")
COLUMNAS = {
    "s2": ["id", "fecha", "frac_valida"] + S2_VARS + ["bandera", "sector"],
    "s1": ["id", "fecha", "orbita"] + S1_VARS,
    "clima": ["fecha"] + [VAR[v].col for v in CLIMA_VARS],
    "riegos": ["fecha", "lote_medido", "m3", VAR["riego_mm"].col],
    "registros": ["objectid", "fecha_obs", "estacion", "lote"] + [v.col for v in ENC_VARS],
}
# columnas con nombres de personas o con quien llenó el formulario: nunca se leen
PROHIBIDAS = {"observador", "responsable", "responsable_txt", "Creator", "Editor", "nota", "comentario",
              "comentarios_adicionales", "comentario_alerta", "globalid"}
DERIVADAS = ("lotes", "s2", "s1", "clima", "riegos", "encuesta")
ARCHIVO = {"lotes": "lotes.csv", "s2": "s2_lotes.csv", "s1": "s1_lotes.csv", "clima": "clima.csv",
           "riegos": "riegos.csv", "encuesta": "encuesta.csv"}


def granja_dir():
    return os.path.abspath(os.environ.get("GRANJA_DIR") or OMISION)


def disponible(d=None):
    d = d or granja_dir()
    return all(os.path.exists(os.path.join(d, FUENTES[k])) for k in ("s2", "s1", "clima", "riegos", "visitas"))


def leer_crudos(d=None):
    """Tablas de origen con las columnas mínimas. No lee columnas con nombres de personas."""
    d = d or granja_dir()
    out = {}
    for k, rel in FUENTES.items():
        ruta = os.path.join(d, rel)
        if not os.path.exists(ruta):
            continue
        if k in COLUMNAS:
            want = set(COLUMNAS[k])
            out[k] = pd.read_csv(ruta, usecols=lambda c, want=want: c in want)
        else:
            out[k] = pd.read_csv(ruta, usecols=lambda c: c not in PROHIBIDAS)
    return out


class Datos:
    """Tablas derivadas y calendario (un índice de día por fecha, del primer al último día del clima)."""

    def __init__(self, lotes, s2, s1, clima, riegos, encuesta):
        self.lotes, self.s2, self.s1, self.clima, self.riegos, self.encuesta = lotes, s2, s1, clima, riegos, encuesta
        self.dias = pd.date_range(clima.fecha.min(), clima.fecha.max(), freq="D")
        self.dia_str = [x.strftime("%Y-%m-%d") for x in self.dias]
        self.dia_idx = {s: i for i, s in enumerate(self.dia_str)}
        self.nd = len(self.dias)
        self.sector = dict(zip(lotes.lote, lotes.sector))

    def tablas(self):
        return {k: getattr(self, k) for k in DERIVADAS}

    def resumen(self):
        """Conteos por tabla (agregado, sin valores)."""
        out = {k: int(len(t)) for k, t in self.tablas().items()}
        out["s2_validas"] = int(self.s2.valida.sum())
        out["dias"] = self.nd
        return out


def derivar(crudos):
    s2 = crudos["s2"].rename(columns={"id": "lote"}).copy()
    s2["bandera"] = s2.bandera.astype(str).str.lower().isin(["true", "1"])
    s2["valida"] = (~s2.bandera) & (s2.frac_valida >= FRAC_MIN)
    s2 = s2[["lote", "fecha"] + S2_VARS + ["frac_valida", "bandera", "valida", "sector"]]
    s2 = s2.sort_values(["lote", "fecha"], kind="stable").reset_index(drop=True)
    lotes = s2.drop_duplicates("lote")[["lote", "sector"]].sort_values("lote").reset_index(drop=True)
    s1 = crudos["s1"].rename(columns={"id": "lote"})[["lote", "fecha", "orbita"] + S1_VARS]
    s1 = s1[s1.lote.isin(lotes.lote)].sort_values(["lote", "fecha"], kind="stable").reset_index(drop=True)
    clima = crudos["clima"].rename(columns={VAR[v].col: v for v in CLIMA_VARS})[["fecha"] + CLIMA_VARS]
    clima = clima.sort_values("fecha").reset_index(drop=True)
    rg = crudos["riegos"].rename(columns={"lote_medido": "lote", VAR["riego_mm"].col: "riego_mm"})
    rg = rg[rg.lote.isin(lotes.lote) & rg.riego_mm.notna()][["lote", "fecha", "riego_mm", "m3"]]
    rg = rg.sort_values(["lote", "fecha"], kind="stable").reset_index(drop=True)
    enc = crudos["visitas"][[c for c in crudos["visitas"].columns if c not in PROHIBIDAS]]
    enc = enc.rename(columns={"objectid": "captura"})
    enc = enc[enc.lote.isin(lotes.lote)].sort_values(["lote", "fecha", "estacion", "captura"], kind="stable")
    enc = enc.reset_index(drop=True)
    D = Datos(lotes, s2, s1, clima, rg, enc)
    for k in ("s2", "s1", "riegos", "encuesta"):
        t = getattr(D, k)
        fuera = ~t.fecha.isin(D.dia_idx)
        if fuera.any():
            raise ValueError("%s: %d fechas fuera del calendario del clima" % (k, int(fuera.sum())))
    return D


def guardar(D, destino=None):
    destino = destino or DESTINO
    os.makedirs(destino, exist_ok=True)
    rutas = []
    for k, t in D.tablas().items():
        ruta = os.path.join(destino, ARCHIVO[k])
        t.to_csv(ruta, index=False)
        rutas.append(ruta)
    return rutas


def cargar(destino=None):
    destino = destino or DESTINO
    t = {k: pd.read_csv(os.path.join(destino, ARCHIVO[k])) for k in DERIVADAS}
    return Datos(**t)


def _viejas(d, destino):
    rutas = [os.path.join(destino, ARCHIVO[k]) for k in DERIVADAS]
    if not all(os.path.exists(r) for r in rutas):
        return True
    fuentes = [os.path.join(d, rel) for rel in FUENTES.values() if os.path.exists(os.path.join(d, rel))]
    return min(os.path.getmtime(r) for r in rutas) < max(os.path.getmtime(f) for f in fuentes)


def preparar(d=None, destino=None, forzar=False):
    """Lee GRANJA_DIR, deriva y deja los CSV en data/granja/. Devuelve (Datos, crudos)."""
    d, destino = d or granja_dir(), destino or DESTINO
    if not disponible(d):
        raise FileNotFoundError("no hay datos de la granja en GRANJA_DIR = %s" % d)
    crudos = leer_crudos(d)
    D = derivar(crudos)
    if forzar or _viejas(d, destino):
        guardar(D, destino)
    return D, crudos


# ----------------------------------------------------------------------
# datos inventados con la misma forma (pruebas sin datos privados)
# ----------------------------------------------------------------------
def crudos_sinteticos(semilla=0, n_dias=150):
    """Tablas de origen inventadas: 6 lotes en 2 sectores, 2 lotes con estaciones, un año que no existe."""
    rng = np.random.RandomState(semilla)
    fechas = [x.strftime("%Y-%m-%d") for x in pd.date_range("2030-03-01", periods=n_dias)]
    lotes = [("L1", "X1"), ("L2", "X1"), ("L3", "X1"), ("L4", "X2"), ("L5", "X2"), ("L6", "X2")]
    s2, s1 = [], []
    for lote, sec in lotes:
        base, amp = rng.uniform(0.15, 0.35), rng.uniform(0.4, 0.6)
        for k in range(2, n_dias, 5):
            ndvi = base + amp * np.sin(np.pi * k / n_dias) + rng.normal(0, 0.02)
            s2.append({"id": lote, "fecha": fechas[k], "frac_valida": 1.0 if rng.rand() > 0.15 else
                       rng.uniform(0.5, 0.95), "ndvi": ndvi, "ndre": 0.7 * ndvi + rng.normal(0, 0.01),
                       "ndmi": ndvi - 0.4 + rng.normal(0, 0.02), "cire": 6 * ndvi + rng.normal(0, 0.1),
                       "msi": 1.3 - ndvi + rng.normal(0, 0.02), "savi": 0.6 * ndvi + rng.normal(0, 0.01),
                       "evi": 0.8 * ndvi + rng.normal(0, 0.01), "bandera": bool(rng.rand() < 0.1), "sector": sec})
        for k in range(1, n_dias, 6):
            s1.append({"id": lote, "fecha": fechas[k], "orbita": 41 if k % 12 == 1 else 78,
                       "vv_db": -10 + rng.normal(0, 1.5), "vh_db": -17 + rng.normal(0, 1.5)})
    lluvia = np.where(rng.rand(n_dias) < 0.3, rng.gamma(1.5, 6.0, n_dias), 0.0)
    lluvia[[11, 57]] = np.nan
    tmax = 26 + 4 * np.sin(np.arange(n_dias) / 20.0) + rng.normal(0, 1, n_dias)
    tmin = tmax - rng.uniform(10, 16, n_dias)
    clima = pd.DataFrame({"fecha": fechas, "tmax": tmax, "tmin": tmin, "gdd_horario": (tmax + tmin) / 2 - 10,
                          "et0_pm": rng.uniform(2, 7, n_dias), "lluvia": lluvia,
                          "radiacion_mj_m2": rng.uniform(8, 29, n_dias)})
    riegos = []
    for lote, dias in (("L2", (20, 21, 21, 24, 40)), ("L4", (22, 23, 37)), ("L5", (25,)), ("ZZ", (26,))):
        for k in dias:
            riegos.append({"fecha": fechas[k], "lote_medido": lote, "m3": float(rng.uniform(500, 2000)),
                           "lamina_mm_reportada": float(np.round(rng.uniform(40, 130), 1)), "nota": "texto libre"})
    etapas, suelos, estres = VAR["etapa"].cods, VAR["suelo"].cods, VAR["estres"].cods
    vis, reg, oid = [], [], 0
    for lote, ests in (("L1", ("P1", "P2", "P3")), ("L4", ("Q1", "Q2", "Q3"))):
        for k in range(40, 131, 10):
            for est in ests + ((ests[0],) if k == 60 else ()):      # una estación repetida un día
                if rng.rand() < 0.1:
                    continue
                oid += 1
                e = min(3, (k - 40) // 25)
                su = rng.randint(0, 5) if rng.rand() > 0.05 else np.nan
                es = rng.choice([0, 0, 0, 1, 2])
                b = {c: (float(rng.rand() < 0.3) if rng.rand() > 0.03 else np.nan)
                     for c in ("plagas", "enfermedad_foliar", "encharcamiento", "acame", "clorosis_n", "senescencia")}
                alt, hoj = int(20 + 2.5 * k + rng.normal(0, 8)), float(min(17, 4 + k // 10 + rng.randint(0, 2)))
                cob = float(rng.uniform(0.2, 0.9)) if rng.rand() < 0.3 else np.nan
                vis.append({"objectid": oid, "estacion": est, "fecha": fechas[k], "lote": lote, "sector": "X",
                            "observador": "o1", "etapa_fenologica": e, "condicion_suelo": su, "estres_hidrico": es,
                            "altura_cm": alt, "n_hojas_collar": hoj, "fgcc_canopeo": cob, "ndvi": 0.5,
                            "lluvia_7d": 3.0, **b})
                sn = {c: (np.nan if x != x else ("si" if x else "no")) for c, x in b.items()}
                reg.append({"objectid": oid, "fecha_obs": fechas[k] + " 10:30:00", "estacion": est, "lote": lote,
                            "responsable": "nombre inventado", "etapa_fenologica": etapas[e],
                            "condicion_suelo": np.nan if su != su else suelos[int(su)],
                            "estres_hidrico": estres[es], "altura_cm": alt, "n_hojas_collar": hoj,
                            "fgcc_canopeo": cob, **sn})
    val = pd.DataFrame([
        {"campo": "fgcc_canopeo", "producto": "ndvi", "n": 52, "dentro_del_dia": 0.6, "confirma": True,
         "prueba_que_decide": "dentro del lote y el día"},
        {"campo": "plagas", "producto": "ndvi", "n": 280, "dentro_del_dia": 0.0, "confirma": False,
         "prueba_que_decide": "dentro del lote y el día"},
        {"campo": "condicion_suelo", "producto": "lluvia_7d", "n": 272, "dentro_del_dia": -0.7, "confirma": True,
         "prueba_que_decide": "descontando la temporada"},
        {"campo": "acame", "producto": "vh_cambio_db", "n": 278, "dentro_del_dia": 0.0, "confirma": False,
         "prueba_que_decide": "dentro del lote y el día"}])
    crudos = {"s2": pd.DataFrame(s2), "s1": pd.DataFrame(s1), "clima": clima, "riegos": pd.DataFrame(riegos),
              "visitas": pd.DataFrame(vis), "registros": pd.DataFrame(reg), "validacion": val}
    # igual que leer_crudos: las columnas prohibidas no pasan
    for k in ("riegos", "visitas", "registros"):
        crudos[k] = crudos[k][[c for c in crudos[k].columns if c not in PROHIBIDAS]]
    return crudos


def main():
    D, _ = preparar(forzar=True)
    print("tablas derivadas en %s" % os.path.relpath(DESTINO, RAIZ))
    for k, n in D.resumen().items():
        print("  %-12s %6d" % (k, n))


if __name__ == "__main__":
    main()
