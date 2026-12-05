# -*- coding: utf-8 -*-
"""
Tarifas y precios de la calificacion economica del AGC 2019 (data/agc2019/Economics.pdf)
y series diarias derivadas que se agregan al arbol economico.

  ganancia neta = ingreso - costo fijo (plantas) - costos variables
  ingreso       = kg clase A * precio + kg clase B * precio / 2
  precio        = tabla por periodos de dos semanas, columnas Brix 10 y Brix 6

Supuestos que el PDF no fija (ver docs/criterio_preguntas.md): el Brix de una cosecha es
el ultimo analisis en o antes de la fecha (antes del primero, el primero) y el precio con
Brix intermedio se interpola linealmente entre las columnas, recortando fuera de [6, 10].

Este modulo calcula las series con numpy para el arbol; las referencias de queries.Oracle
se calculan aparte con pandas y las pruebas comparan ambas.
"""
import numpy as np
import pandas as pd

LABOR = 0.0085            # EUR por tallo/m2 por dia
ELEC_PEAK = 0.08          # EUR/kWh de 07:00 a 23:00
ELEC_OFFPEAK = 0.04       # EUR/kWh fuera de pico
HEAT = 0.0083             # EUR/MJ
CO2_LOW = 0.08            # EUR/kg los primeros CO2_TIER kg/m2 de la temporada
CO2_HIGH = 0.2            # EUR/kg despues
CO2_TIER = 12.0           # kg/m2
PLANT = 2.20              # EUR por planta de 2 tallos (todos los equipos)
CLASS_B = 0.5             # la clase B vale la mitad

# Tabla 1 del PDF: inicio del periodo, EUR/kg con Brix 10, EUR/kg con Brix 6
PRICE_TABLE = [
    ("2020-01-01", 5.00, 3.00), ("2020-01-15", 5.20, 3.50), ("2020-01-29", 4.50, 3.50),
    ("2020-02-12", 4.20, 2.80), ("2020-02-26", 3.80, 2.50), ("2020-03-11", 3.20, 2.20),
    ("2020-03-25", 2.80, 2.00), ("2020-04-08", 2.60, 1.80), ("2020-04-22", 2.40, 1.60),
    ("2020-05-06", 2.50, 1.40), ("2020-05-20", 2.60, 1.20), ("2020-06-03", 2.50, 1.10),
    ("2020-06-17", 2.50, 1.10),
]
BRIX_LO, BRIX_HI = 6.0, 10.0

# rangos agronomicos de clima (horas fuera de rango) y su variable derivada diaria
BANDS = {"Tair": (17.0, 27.0), "Rhair": (60.0, 90.0)}
BAND_VAR = {"Tair": "TairFuera", "Rhair": "RhFuera"}


def co2_cost_cum(kg):
    """Costo acumulado del CO2 para un consumo acumulado kg (kg/m2)."""
    kg = np.asarray(kg, dtype=float)
    return CO2_LOW * np.minimum(kg, CO2_TIER) + CO2_HIGH * np.maximum(kg - CO2_TIER, 0.0)


def price_per_kg(brix10, brix6, brix):
    f = (np.clip(brix, BRIX_LO, BRIX_HI) - BRIX_LO) / (BRIX_HI - BRIX_LO)
    return brix6 + (brix10 - brix6) * f


def _last_on_or_before(day_ns, t_ns, values):
    """values[k] con t[k] <= dia mas reciente; antes del primero, el primero."""
    k = np.searchsorted(t_ns, day_ns, side="right") - 1
    return np.asarray(values, dtype=float)[np.clip(k, 0, len(t_ns) - 1)]


def hours_outside(arr5, lo, hi):
    """Horas por dia con valor < lo o > hi; arr5 es (dias, 288). NaN si el dia no tiene datos."""
    out = ((arr5 < lo) | (arr5 > hi)).sum(axis=1) * 5.0 / 60.0
    return np.where(np.isfinite(arr5).any(axis=1), out, np.nan)


def derive_daily(days, dd, stems, plants, tss, five=None, decs=None):
    """
    Series diarias derivadas de un compartimento.
      days    DatetimeIndex del periodo
      dd      DataFrame diario con Heat_cons, ElecHigh, ElecLow, CO2_cons, ProdA, ProdB
              (ProdA y ProdB valen 0 los dias sin cosecha)
      stems   Series tallos/m2 por fecha de registro (CropParameters)
      plants  plantas/m2 al inicio
      tss     Series Brix por fecha de analisis (TomQuality)
      five    dict var -> arreglo (dias, 288) para las horas fuera de rango
    """
    day_ns = days.values.astype("datetime64[ns]").astype(np.int64)
    heat, eh, el = (dd[c].values.astype(float) for c in ("Heat_cons", "ElecHigh", "ElecLow"))
    co2 = dd["CO2_cons"].values.astype(float)
    pa, pb = dd["ProdA"].values.astype(float), dd["ProdB"].values.astype(float)
    out = {}
    out["ProdTot"] = pa + pb
    out["ElecTot"] = eh + el
    out["CostHeat"] = heat * HEAT
    out["CostElec"] = eh * ELEC_PEAK + el * ELEC_OFFPEAK
    cum = np.cumsum(np.nan_to_num(co2))
    cc = co2_cost_cum(cum)
    out["CostCO2"] = np.where(np.isfinite(co2), np.diff(np.concatenate([[0.0], cc])), np.nan)
    st = stems.dropna()
    st_ns = st.index.values.astype("datetime64[ns]").astype(np.int64)
    out["CostLabor"] = LABOR * _last_on_or_before(day_ns, st_ns, st.values)
    tq = tss.dropna()
    tq_ns = tq.index.values.astype("datetime64[ns]").astype(np.int64)
    brix = _last_on_or_before(day_ns, tq_ns, tq.values)
    pt_ns = pd.to_datetime([r[0] for r in PRICE_TABLE]).values.astype("datetime64[ns]").astype(np.int64)
    p10 = _last_on_or_before(day_ns, pt_ns, [r[1] for r in PRICE_TABLE])
    p6 = _last_on_or_before(day_ns, pt_ns, [r[2] for r in PRICE_TABLE])
    price = price_per_kg(p10, p6, brix)
    out["Income"] = np.where(pa + pb > 0, pa * price + pb * price * CLASS_B, 0.0)
    profit = out["Income"] - out["CostHeat"] - out["CostElec"] - out["CostCO2"] - out["CostLabor"]
    profit[0] -= PLANT * plants
    out["Profit"] = profit
    if five is not None:
        for var, (lo, hi) in BANDS.items():
            a = five[var]
            if decs is not None:
                a = np.round(a, decs[var])
            out[BAND_VAR[var]] = hours_outside(a, lo, hi)
    return pd.DataFrame(out, index=days)
