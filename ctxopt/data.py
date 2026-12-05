# -*- coding: utf-8 -*-
"""
Carga del Autonomous Greenhouse Challenge, 2nd edition (Hemming et al., 2020, CC0).

Produce, para cada compartimento, una tabla de 5 minutos y una tabla diaria con
las variables del catalogo VARS. El tiempo viene en formato serial de Excel
(dias desde 1899-12-30); se redondea al multiplo de 5 minutos mas cercano.

Con econ=True (arbol economico, Midterm 2) agrega ProdB y las variables derivadas de
ECON_VARS (costos, ingreso, ganancia, horas fuera de rango), corrige dos errores de los
CSV de Reference y guarda en Dataset.aux las tablas crudas que usa queries.OracleEcon.
Con econ=False el resultado es identico al del Midterm 1.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import economics

COMPARTMENTS = ["Reference", "AICU", "Automatoes", "Digilog", "IUACAAS", "TheAutomators"]
EXTERIOR = "Exterior"
ALL_COMPS = COMPARTMENTS + [EXTERIOR]
EXCEL_EPOCH = pd.Timestamp("1899-12-30")


@dataclass(frozen=True)
class Var:
    name: str      # columna en el CSV
    desc: str      # descripcion en espanol (va en el contexto)
    unit: str
    dec: int       # decimales al escribir el valor
    freq: str      # "5min" o "dia"
    source: str    # archivo CSV
    flow: bool = False   # True si tiene sentido sumar (consumos, riego, cosecha)


VARS = [
    Var("Tair", "temperatura del aire", "°C", 1, "5min", "GreenhouseClimate"),
    Var("Rhair", "humedad relativa del aire", "%", 1, "5min", "GreenhouseClimate"),
    Var("CO2air", "concentración de CO2 del aire", "ppm", 0, "5min", "GreenhouseClimate"),
    Var("HumDef", "déficit de humedad", "g/m3", 1, "5min", "GreenhouseClimate"),
    Var("PipeLow", "temperatura del tubo de calefacción de riel", "°C", 1, "5min", "GreenhouseClimate"),
    Var("PipeGrow", "temperatura del tubo de calefacción de cultivo", "°C", 1, "5min", "GreenhouseClimate"),
    Var("Tot_PAR", "PAR total interior (sol y lámparas)", "umol/m2/s", 0, "5min", "GreenhouseClimate"),
    Var("AssimLight", "lámparas HPS encendidas", "%", 0, "5min", "GreenhouseClimate"),
    Var("VentLee", "apertura de ventilas de sotavento", "%", 0, "5min", "GreenhouseClimate"),
    Var("EnScr", "apertura de la pantalla energética", "%", 0, "5min", "GreenhouseClimate"),
    Var("EC_drain_PC", "conductividad eléctrica del drenaje", "dS/m", 1, "5min", "GreenhouseClimate"),
    Var("pH_drain_PC", "pH del drenaje", "-", 1, "5min", "GreenhouseClimate"),
    Var("Heat_cons", "consumo de energía de calefacción", "MJ/m2 por día", 2, "dia", "Resources", True),
    Var("ElecHigh", "electricidad de iluminación en horas pico", "kWh/m2 por día", 2, "dia", "Resources", True),
    Var("ElecLow", "electricidad de iluminación en horas valle", "kWh/m2 por día", 2, "dia", "Resources", True),
    Var("CO2_cons", "consumo de CO2", "kg/m2 por día", 4, "dia", "Resources", True),
    Var("Irr", "agua de riego", "L/m2 por día", 2, "dia", "Resources", True),
    Var("Drain", "agua de drenaje", "L/m2 por día", 2, "dia", "Resources", True),
    Var("ProdA", "cosecha de tomate clase A", "kg/m2 por cosecha", 2, "dia", "Production", True),
    # exterior (estacion meteorologica, compartida)
    Var("Tout", "temperatura exterior", "°C", 1, "5min", "Weather"),
    Var("Rhout", "humedad relativa exterior", "%", 1, "5min", "Weather"),
    Var("Iglob", "radiación solar global exterior", "W/m2", 0, "5min", "Weather"),
    Var("Windsp", "velocidad del viento", "m/s", 1, "5min", "Weather"),
]
# arbol economico: variables nuevas por compartimento (no entran al arbol del Midterm 1)
ECON_VARS = [
    Var("ProdB", "cosecha de tomate clase B", "kg/m2 por día", 4, "dia", "Production", True),
    Var("ProdTot", "cosecha total de tomate (clase A más clase B)", "kg/m2 por día", 4, "dia", "Derived", True),
    Var("ElecTot", "electricidad de iluminación total (pico más valle)", "kWh/m2 por día", 2, "dia", "Derived", True),
    Var("CostHeat", "costo de calefacción", "€/m2 por día", 4, "dia", "Derived", True),
    Var("CostElec", "costo de electricidad de iluminación", "€/m2 por día", 4, "dia", "Derived", True),
    Var("CostCO2", "costo de CO2", "€/m2 por día", 5, "dia", "Derived", True),
    Var("CostLabor", "costo de mano de obra", "€/m2 por día", 4, "dia", "Derived", True),
    Var("Income", "ingreso por venta de tomate", "€/m2 por día", 3, "dia", "Derived", True),
    Var("Profit", "ganancia neta (ingreso menos costos; plantas el primer día)", "€/m2 por día", 4, "dia",
        "Derived", True),
    Var("TairFuera", "horas con temperatura del aire fuera de 17 a 27 °C", "h por día", 2, "dia", "Derived", True),
    Var("RhFuera", "horas con humedad relativa del aire fuera de 60 a 90 %", "h por día", 2, "dia", "Derived", True),
]
ALL_VARS = VARS + ECON_VARS
VAR = {v.name: v for v in ALL_VARS}
EXTERIOR_VARS = [v.name for v in VARS if v.source == "Weather"]
GREENHOUSE_VARS = [v.name for v in VARS if v.source != "Weather"]
ECON_GREENHOUSE_VARS = GREENHOUSE_VARS + [v.name for v in ECON_VARS]
HARVEST_VARS = ("ProdA", "ProdB", "ProdTot", "Income")      # suma semanal con numero de cosechas
ECON_UNITS = {"ProdA": "kg/m2 por día"}                      # en el arbol economico los dias sin cosecha valen 0

# correcciones documentadas de los CSV (serial de Excel original -> corregido)
DATE_FIXES = {("Reference", "Production"): {43510.0: 43875.0}}    # 2019-02-14 -> 2020-02-14 (error de anio)
QUALITY_COLS = ["time", "Flavour", "TSS", "Acid", "Juice", "Bite", "Weight", "DMC_fruit"]


def vars_of(comp, econ=False):
    if comp == EXTERIOR:
        return EXTERIOR_VARS
    return ECON_GREENHOUSE_VARS if econ else GREENHOUSE_VARS


def excel_to_ts(x):
    """Serial de Excel -> Timestamp redondeado a 5 minutos."""
    t = EXCEL_EPOCH + pd.to_timedelta(np.asarray(x, dtype=float), unit="D")
    return pd.DatetimeIndex(t).round("5min")


def _read(path, fixes=None):
    df = pd.read_csv(path, low_memory=False, na_values=["NaN", "nan", " NaN"])
    df.columns = [c.strip().lstrip("%").strip() for c in df.columns]
    tcol = df.columns[0]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[tcol])
    if fixes:
        df[tcol] = df[tcol].replace(fixes)
    df.index = excel_to_ts(df[tcol].values)
    return df.drop(columns=[tcol])


def _read_quality(path):
    """TomQuality por posicion: el encabezado de Reference no tiene la coma entre Weight y DMC_fruit."""
    df = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    df = df.iloc[:, :len(QUALITY_COLS)]
    df.columns = QUALITY_COLS[:df.shape[1]]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    df = df.dropna(subset=["time"])
    df.index = excel_to_ts(df["time"].values).normalize()
    return df.drop(columns=["time"])


@dataclass
class Dataset:
    five: dict     # comp -> DataFrame de 5 min (indice = Timestamp)
    daily: dict    # comp -> DataFrame diario (indice = fecha a medianoche)
    start: pd.Timestamp
    end: pd.Timestamp   # ultimo dia (inclusive)
    econ: bool = False
    aux: dict = None    # solo econ: comp -> tablas crudas (cosechas, tallos, plantas, Brix)

    @property
    def days(self):
        return pd.date_range(self.start, self.end, freq="D")

    def var_names(self, comp):
        return vars_of(comp, self.econ)

    def unit(self, var):
        return ECON_UNITS.get(var, VAR[var].unit) if self.econ else VAR[var].unit


def load(data_dir, econ=False):
    """Lee los CSV del AGC 2019 y devuelve un Dataset recortado al periodo comun."""
    five, daily, aux = {}, {}, {}
    wx = _read(os.path.join(data_dir, "Weather", "Weather.csv"))
    wx = wx[~wx.index.duplicated()]
    start = wx.index.min().normalize()
    # ultimo dia completo de clima
    end = (wx.index.max() - pd.Timedelta("5min")).normalize()
    full = pd.date_range(start, end + pd.Timedelta("23h55min"), freq="5min")
    five[EXTERIOR] = wx.reindex(full)[EXTERIOR_VARS]
    daily[EXTERIOR] = pd.DataFrame(index=pd.date_range(start, end, freq="D"))
    for comp in COMPARTMENTS:
        d = os.path.join(data_dir, comp)
        g = _read(os.path.join(d, "GreenhouseClimate.csv"))
        g = g[~g.index.duplicated()]
        cols5 = [v.name for v in VARS if v.source == "GreenhouseClimate"]
        five[comp] = g.reindex(full)[cols5]
        r = _read(os.path.join(d, "Resources.csv"))
        r.index = r.index.normalize()
        p = _read(os.path.join(d, "Production.csv"))
        p.index = p.index.normalize()
        p = p.groupby(level=0).sum(min_count=1)
        days = pd.date_range(start, end, freq="D")
        dd = r.reindex(days)[[v.name for v in VARS if v.source == "Resources"]]
        dd["ProdA"] = p["ProdA"].reindex(days)   # NaN si no hubo cosecha ese dia
        if econ:
            dd = dd.drop(columns=["ProdA"])
            p = _read(os.path.join(d, "Production.csv"), DATE_FIXES.get((comp, "Production")))
            p.index = p.index.normalize()
            p = p.groupby(level=0)[["ProdA", "ProdB"]].sum(min_count=1)
            p = p[(p.index >= start) & (p.index <= end)]
            dd["ProdA"] = p["ProdA"].reindex(days).fillna(0.0)
            dd["ProdB"] = p["ProdB"].reindex(days).fillna(0.0)
            cp = _read(os.path.join(d, "CropParameters.csv"))
            cp.index = cp.index.normalize()
            tq = _read_quality(os.path.join(d, "TomQuality.csv"))
            plants = float(cp["plant_dens"].dropna().iloc[0])
            arr5 = {v: five[comp][v].values.astype(float).reshape(len(days), 288) for v in ("Tair", "Rhair")}
            der = economics.derive_daily(days, dd, cp["stem_dens"], plants, tq["TSS"], five=arr5,
                                         decs={v: VAR[v].dec for v in arr5})
            dd = pd.concat([dd, der], axis=1)
            aux[comp] = {"production": p, "stems": cp["stem_dens"].dropna(), "plants": plants,
                         "tss": tq["TSS"].dropna()}
        daily[comp] = dd
    return Dataset(five=five, daily=daily, start=start, end=end, econ=econ, aux=aux if econ else None)


def series_day(ds, comp, var, day):
    """Valores de 5 min de un dia (288 valores, NaN si faltan)."""
    s = ds.five[comp][var]
    t0 = pd.Timestamp(day)
    return s.loc[t0: t0 + pd.Timedelta("23h55min")].values


def daily_value(ds, comp, var, day):
    return ds.daily[comp][var].get(pd.Timestamp(day), np.nan)


def weeks(ds):
    """Semanas de lunes a domingo que cubren el periodo: lista de (lunes, [dias])."""
    out = []
    d0 = ds.start - pd.Timedelta(days=ds.start.weekday())
    while d0 <= ds.end:
        days = [d for d in pd.date_range(d0, d0 + pd.Timedelta(days=6)) if ds.start <= d <= ds.end]
        out.append((d0, days))
        d0 += pd.Timedelta(days=7)
    return out
