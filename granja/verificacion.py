# -*- coding: utf-8 -*-
"""
verificacion.py  Verificación en línea: un dato del satélite o de un modelo contra lo que se vio en campo.

Responde la pregunta del profesor (docs/diseno_granja.md, secciones 6 y 13): para un lote, una variable y una
ventana de fechas, ¿el campo confirma el dato, lo contradice o no lo puede ver? El estado es determinista: sale
de las tablas, no lo decide el modelo de lenguaje. El modelo solo lo redacta.

REGLAS. La tolerancia de valor y la de tiempo se fijaron antes de contar cuántos casos quedan en cada estado y
no se tocaron después. Hubo un cambio tras la primera medición y está dicho en la regla 1.

1. Empate con el campo. Cada estación es una unidad de muestreo: sus capturas se promedian primero y cada
   estación pesa lo mismo. Las capturas de un lote son las que la tabla de la encuesta le asigna (por la
   estación anotada). La geometría las comprueba (punto en polígono o, si cae en el camino, el lote más
   cercano) y la evidencia dice cuántas coinciden. Cada captura se empata con la fecha del dato más cercana.
   Tolerancia de tiempo: hasta DIAS_PRINCIPAL días es evidencia principal. De ahí hasta DIAS_DEBIL días es
   evidencia débil y solo se usa si no hay principal. Más lejos no se usa.
   El valor del satélite que se compara es el del polígono de la misma estación el día de la captura (la tabla
   ya empatada, de donde salió la recta y su error). El valor del lote va en la evidencia, con su diferencia
   contra las estaciones. Esto se cambió después de la primera medición: la primera versión comparaba el valor
   del lote y su error contra la foto era mayor que el de la pareja medida (ver la sección 13 del diseño). La
   tolerancia y los días no se tocaron.

2. Estado, uno de cuatro:
     confirmado                    La pareja se puede comparar por valor, hay capturas cercanas y los dos
                                   valores coinciden dentro de la tolerancia de la pareja.
     contradicho                   Lo mismo, pero no coinciden. Manda el campo.
     no_verificable_por_satelite   La variable tiene parejas de campo contra satélite o modelo y el estudio no
                                   confirmó ninguna (plaga, enfermedad, estrés, color de hoja, acame). Se
                                   responde con el dato de campo si lo hay.
     sin_campo                     No hay comparación por valor con el campo: la variable no tiene pareja, no
                                   hay capturas cercanas con el dato comparable, o la pareja confirmada no
                                   tiene relación calibrada.
   El campo `nivel` dice de qué nivel es el veredicto: "valor" (se compararon dos números), "producto" (el
   estudio confirma la pareja en general, sin comparar este valor) o "ninguno". Una pareja confirmada solo por
   una correlación o un AUC nunca da un `confirmado`: da `sin_campo` con nivel "producto" y
   veredicto_producto = "confirmado_en_general".

3. Qué parejas se comparan por valor. Solo aquellas donde el producto se convierte a la misma magnitud que mide
   el campo, con una relación calibrada y con su error medido en el estudio. Hoy es una: la cobertura del dosel
   en foto cenital contra el NDVI, con la recta de resultados/conjunto/cobertura_calibrada.json (bajo
   GRANJA_DIR). Una correlación de rangos o un AUC dicen que dos cosas suben juntas, no cuánto debe valer una
   dada la otra: con eso no se compara un valor. El estudio de fotos trae rectas entre el verdor relativo de la
   foto y los índices y cortes de sí o no. No se usan para comparar valores: ligan magnitudes distintas y
   experiments/granja_verificacion.py reporta qué tan poco explican. Esas parejas dan veredicto de producto.
   Las parejas del formulario contra la foto (producto "foto_...") son campo contra campo: van a la evidencia
   y no deciden si el satélite ve la variable.

4. Tolerancia de una pareja calibrada: K_SIGMA desviaciones estándar del error de la pareja. El estudio reporta
   el error medio absoluto (dejando un lote fuera). Con error normal la desviación estándar es ese error por
   raíz de π/2, así que tolerancia = K_SIGMA · √(π/2) · error. Con K_SIGMA = 2 deja pasar cerca de 95 % de las
   parejas que sí coinciden, si el error es normal y sin sesgo. Es la misma para una estación que para el
   promedio de varias: el error de un mismo día se comparte entre estaciones y no se reduce al promediar.
   experiments/granja_verificacion.py mide qué tanto se cumple, dejando fuera una estación a la vez.

5. Evidencia que viaja con la respuesta: fecha de la imagen, fracción válida de la escena, días entre imagen y
   captura, estación y fecha de la captura más cercana, capturas y estaciones usadas, qué no distingue el
   satélite, procedencia y eslabón más débil del grafo.

INTERFAZ

  V = abrir()                                    todo con los datos reales de GRANJA_DIR
  V = Verificador(D, pares, calibracion=...)     con tablas propias (pruebas sintéticas)
  r = V.verificar(lote, variable, f0, f1=None, estacion="", debil=True)   →  Verificacion
  r = V.verificar_parte(parte)                   parte = granja.preguntas.Parte (ventana en índices de día)
  V.clasificar(variable)                         ruta de la variable sin mirar fechas (para tablas)
  V.casos()                                      casos reales (lote, variable, fecha) para medir
  aplicar(respuesta_llm, resultado_herramienta, r)   →  respuesta final con su estado (extiende ctxopt.verify.apply)
  combinar([r1, r2, ...])                        estado de una respuesta con varias partes

`variable` es un nombre de granja.catalogo.VAR ("ndvi", "cobertura", "plaga", "lluvia") o "modelo:<nombre>"
(los de granja/catalogo_modelos.json). `lote` es el nombre del lote. Para el clima puede ser "clima" o None y
entonces se usan las capturas de todos los lotes.

Verificacion trae: estado, nivel, motivo, veredicto_producto, fuerza ("principal" o "debil"), valor_satelite
(en unidades del dato de campo), valor_producto (el índice en las estaciones), valor_campo, diferencia, tolerancia,
dato_campo (resúmenes de lo anotado), evidencia (dict), linea (una línea barata para el contexto del LLM),
tokens (los de esa línea con ctxopt.tokens.TokenCounter) y frase (para el usuario).

Cómo conectarlo a la selección. Por pregunta: rs = [V.verificar_parte(p) for p in q.parts]. La línea rs[k].linea
cuesta rs[k].tokens y se puede ofrecer como una opción más de la raíz. Al final:
aplicar(respuesta_llm, sel["tool_answer"], rs). El estado no depende de si la línea cupo en el contexto.

Lo que este módulo lee por su cuenta de GRANJA_DIR (solo lectura): la recta calibrada, y objectid, lon y lat de
la tabla de registros para la comprobación con la geometría. Las salidas de modelos, de data/granja.

Los textos de una verificación con datos reales traen valores por lote y fecha: no van a git.
"""
import datetime
import json
import math
import os
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ctxopt import verify as _verify

from . import catalogo, datos
from . import grafo as _grafo
from .catalogo import VAR

CONFIRMADO, CONTRADICHO = "confirmado", "contradicho"
NO_VERIFICABLE, SIN_CAMPO = "no_verificable_por_satelite", "sin_campo"
ESTADOS = (CONFIRMADO, CONTRADICHO, NO_VERIFICABLE, SIN_CAMPO)
VALOR, PRODUCTO, NINGUNO = "valor", "producto", "ninguno"
PRINCIPAL, DEBIL = "principal", "debil"
EN_GENERAL, NO_CONFIRMADO, SIN_PAREJA = "confirmado_en_general", "no_confirmado", "sin_pareja"

# ---- reglas fijadas (ver el docstring). No se ajustaron con los conteos de estados.
DIAS_PRINCIPAL = 3                      # días entre imagen y captura: evidencia principal
DIAS_DEBIL = 7                          # hasta aquí, evidencia débil
K_SIGMA = 2.0                           # desviaciones estándar del error de la pareja que se toleran
SIGMA_DE_MAE = math.sqrt(math.pi / 2)   # desviación estándar entre error medio absoluto, con error normal
COMPARABLE = {"ndvi": "cobertura"}      # producto → variable de campo con relación calibrada
COMPARABLE_INV = {c: p for p, c in COMPARABLE.items()}
RUTA_CALIBRACION = ("resultados", "conjunto", "cobertura_calibrada.json")
RUTA_VALIDACION = ("resultados", "conjunto", "validacion.csv")
RUTA_REGISTROS = ("datos", "procesados", "registros.csv")
MODELOS_CSV = os.path.join(catalogo.RAIZ, "data", "granja", "modelos_salidas.csv")

MOTIVOS = {
    "valores_coinciden": "los dos valores coinciden dentro de la tolerancia",
    "valores_no_coinciden": "los dos valores no coinciden",
    "satelite_no_lo_ve": "el estudio no confirmó ninguna pareja de campo de esta variable",
    "sin_pareja": "la variable no tiene pareja de campo",
    "sin_capturas_cercanas": "no hay capturas con el dato comparable a %d días o menos" % DIAS_DEBIL,
    "sin_relacion_calibrada": "el estudio confirma la pareja en general y no hay relación calibrada",
}
ETIQUETA = {CONFIRMADO: "confirmado por el campo", CONTRADICHO: "contradicho por el campo",
            NO_VERIFICABLE: "no verificable por satélite", SIN_CAMPO: "sin verificación de campo"}
# El estudio de fotos suma parejas con medidas de la foto. Las que comparan el formulario con la foto (producto
# "foto_ia:..." o "foto_color:...") son campo contra campo: no deciden si el satélite ve la variable.
PREFIJO_FOTO = "foto"
VERDOR_FOTO = ("frac_canopeo_", "gcc_", "exg_")          # verdor relativo de la foto: no es una causa
LECTURA_IA = {"plaga_ia": "plagas", "enfermedad_ia": "enfermedad_foliar", "senescencia_ia": "senescencia",
              "acame_ia": "acame", "encharcado_ia": "encharcamiento", "suelo_ia": "condicion_suelo",
              "enrollamiento_ia_grado": "enrollamiento_foliar", "amarillamiento_ia": "clorosis_n"}
# nodo del grafo de una variable del catálogo cuando no se llama igual
NODO = {"vv_db": "retrodispersion", "vh_db": "retrodispersion", "gdd": "grados_dia", "tmax": "clima",
        "tmin": "clima", "radiacion": "clima", "riego_mm": "bitacora", "etapa": "encuesta"}


# ----------------------------------------------------------------------
# relación calibrada y su tolerancia
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Calibracion:
    """Recta campo = intercepto + pendiente · producto, recortada a [0, 1], con el error medido por el estudio."""
    intercepto: float
    pendiente: float
    error: float              # error medio absoluto, dejando un lote fuera
    n: int = 0
    fuente: str = ""

    @property
    def sigma(self):
        return self.error * SIGMA_DE_MAE

    @property
    def tolerancia(self):
        return K_SIGMA * self.sigma

    def estimar(self, x):
        return np.clip(self.intercepto + self.pendiente * np.asarray(x, dtype=np.float64), 0.0, 1.0)


def leer_calibracion(granja_dir=None):
    """La recta de cobertura del estudio (GRANJA_DIR/resultados/conjunto/cobertura_calibrada.json), o None."""
    ruta = os.path.join(granja_dir or datos.granja_dir(), *RUTA_CALIBRACION)
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf8") as f:
        d = json.load(f)
    return Calibracion(float(d["fc_calibrada"]["intercepto"]), float(d["fc_calibrada"]["pendiente_ndvi"]),
                       float(d["error_calibrada"]), int(d.get("n", 0)), "/".join(RUTA_CALIBRACION))


# ----------------------------------------------------------------------
# resultado
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Verificacion:
    lote: str
    variable: str
    f0: str
    f1: str
    estacion: str
    estado: str
    nivel: str
    motivo: str
    veredicto_producto: str
    fuerza: str = None                # principal o debil (tolerancia de tiempo de la evidencia usada)
    valor_satelite: float = None      # lo que el satélite dice, en unidades del dato de campo
    valor_producto: float = None      # el índice en los polígonos de las estaciones empatadas (promedio)
    valor_campo: object = None
    diferencia: float = None          # valor_satelite menos valor_campo
    tolerancia: float = None
    unidad: str = None
    pareja: dict = None               # la pareja que decidió: campo, producto, relación, error y regla
    dato_campo: list = field(default_factory=list)
    evidencia: dict = field(default_factory=dict)
    linea: str = ""
    tokens: int = None
    frase: str = ""
    detalle: str = ""                 # las frases de evidencia con que cierra `frase`

    def a_dict(self):
        return asdict(self)

    @property
    def por_valor(self):
        return self.nivel == VALOR


@dataclass
class _Spec:
    variable: str
    rol: str                  # producto, campo o modelo
    grupo: str                # s2, s1, clima, riego, encuesta o modelo
    col: str                  # columna en su tabla (o nombre del modelo)
    nombre: str               # cómo se escribe en una frase
    nodo: str                 # nodo del grafo, o None
    pares: list
    comp_producto: str = None     # producto de la pareja comparable por valor
    comp_campo: str = None        # su variable de campo
    pares_foto: list = field(default_factory=list)    # formulario contra foto: campo contra campo


def _ord(s):
    return datetime.date.fromisoformat(str(s)[:10]).toordinal()


def _iso(o):
    return datetime.date.fromordinal(int(o)).isoformat()


def _cuantos(n, uno, varios):
    return "%d %s" % (n, uno if n == 1 else varios)


def _lista(xs, y="ni"):
    xs = list(xs)
    if len(xs) < 2:
        return "".join(xs)
    return "%s %s %s" % (", ".join(xs[:-1]), y, xs[-1])


def _mayus(t):
    return t[:1].upper() + t[1:]


def _dias(d):
    return "el mismo día" if d == 0 else "a %s" % _cuantos(int(d), "día", "días")


def _de_foto(p):
    """Pareja del formulario contra la foto (campo contra campo)."""
    return str(p["producto"]).startswith(PREFIJO_FOTO)


def _cercana(dato, cap):
    """Para cada captura (ordinal de día), el índice de la fecha de dato más cercana y los días que las separan.
    dato va ordenado. En un empate gana la fecha anterior."""
    dato, cap = np.asarray(dato, dtype=np.int64), np.asarray(cap, dtype=np.int64)
    i = np.searchsorted(dato, cap)
    izq, der = np.clip(i - 1, 0, len(dato) - 1), np.clip(i, 0, len(dato) - 1)
    d_izq, d_der = np.abs(cap - dato[izq]), np.abs(dato[der] - cap)
    return np.where(d_izq <= d_der, izq, der), np.minimum(d_izq, d_der)


# ----------------------------------------------------------------------
class Verificador:
    """Tablas, parejas del estudio, relación calibrada y grafo, listos para verificar."""

    def __init__(self, D, pares, calibracion=None, grafo=None, modelos=None, geo=None, contador=None):
        """
        D            granja.datos.Datos (s2 con la columna `valida`, s1, clima, riegos, encuesta, dia_str)
        pares        parejas campo-producto: granja.catalogo.parejas(validacion)
        calibracion  Calibracion de la cobertura contra el NDVI, o None (entonces nada se compara por valor)
        grafo        granja.grafo.Grafo. Por omisión, grafo.base()
        modelos      DataFrame de modelos_salidas (modelo, lote, fecha, ...), o None
        geo          {captura: True o False}: si la geometría pone la captura en el lote de la tabla. O None
        contador     ctxopt.tokens.TokenCounter. Por omisión se crea al primer uso
        """
        self.pares = list(pares)
        self.cal = calibracion
        self.g = grafo if grafo is not None else _grafo.base()
        self.geo = geo
        self._contador = contador
        self.dia_str = list(D.dia_str)
        self._col_nodo = {v["columna"]: v["producto"] for v in _grafo.GRAFO_BASE["verificaciones"]}

        def por_lote(t):
            t = t.copy()
            t["_o"] = [_ord(x) for x in t.fecha]
            t = t.sort_values(["lote", "_o"], kind="stable")
            return {str(k): g.reset_index(drop=True) for k, g in t.groupby("lote", sort=True)}

        self._s2 = por_lote(D.s2[D.s2.valida.astype(bool)])
        self._s1 = por_lote(D.s1)
        self._riego = por_lote(D.riegos)
        cl = D.clima.copy()
        cl["_o"] = [_ord(x) for x in cl.fecha]
        self._clima = cl.sort_values("_o").reset_index(drop=True)
        enc = D.encuesta.copy()
        enc["_o"] = [_ord(x) for x in enc.fecha]
        self._enc = enc.sort_values(["lote", "_o", "estacion", "captura"], kind="stable").reset_index(drop=True)
        self.lotes = sorted(str(x) for x in D.lotes.lote)
        self.lotes_con_estaciones = sorted(str(x) for x in self._enc.lote.unique())
        self._mod = {}
        if modelos is not None and len(modelos):
            m = modelos.dropna(subset=["fecha"]).copy()
            m["_o"] = [_ord(x) for x in m.fecha]
            self._mod = {(str(a), str(b)): g.sort_values("_o").reset_index(drop=True)
                         for (a, b), g in m.groupby(["modelo", "lote"], sort=True)}

    # -- piezas ----------------------------------------------------------------
    @property
    def contador(self):
        if self._contador is None:
            from ctxopt.tokens import TokenCounter
            self._contador = TokenCounter()
        return self._contador

    def _fecha(self, x):
        """Fecha AAAA-MM-DD desde un texto o un índice de día del calendario (None si no trae fecha)."""
        if x is None:
            return None
        if isinstance(x, (int, np.integer)):
            return None if x < 0 else self.dia_str[int(x)]
        return str(x)[:10]

    def _nombre_campo(self, col):
        col = LECTURA_IA.get(col, col)                   # la lectura de la foto nombra lo mismo que el formulario
        if str(col).startswith(VERDOR_FOTO):
            return "verdor de la foto"
        if col in self.g.nodos:
            return self.g.nodos[col]["nombre"]
        hits = [v for v in VAR.values() if v.grupo == "encuesta" and col in (v.name, v.col)]
        return hits[0].desc if hits else str(col).replace("_", " ")

    def _nombre_producto(self, col):
        nodo = self._col_nodo.get(col, NODO.get(col, col))
        return self.g.nodos[nodo]["nombre"] if nodo in self.g.nodos else str(col).replace("_", " ")

    def _resolver(self, variable):
        if variable.startswith("modelo:"):
            nombre = variable.split(":", 1)[1]
            nodo = _grafo.ALIAS.get(nombre, nombre)
            if nodo == "cobertura" and self._comparable_activa():
                s = self._resolver(COMPARABLE_INV["cobertura"])       # la cobertura calibrada es su NDVI
                s.variable, s.nombre = variable, "la cobertura calibrada"
                return s
            en = nodo in self.g.nodos
            pares = [{"campo": p["campo"], "producto": p["columna"], "confirma": p["confirma"],
                      "medida": p["valor"], "prueba": p["medida"], "n": None, "fuente": "grafo"}
                     for p in (self.g.verif[nodo] if en else [])]
            return _Spec(variable, "modelo", "modelo", nombre, self.g.nodos[nodo]["nombre"] if en else nombre,
                         nodo if en else None, pares)
        if variable not in VAR:
            raise KeyError("variable desconocida: %s" % variable)
        v = VAR[variable]
        rol = "campo" if v.grupo == "encuesta" else "producto"
        nodo = NODO.get(variable, v.col if rol == "campo" else variable)
        # las tablas derivadas del clima y de los riegos ya traen el nombre del catálogo. La encuesta, su columna
        todas = catalogo.parejas_de(variable, self.pares)
        s = _Spec(variable, rol, v.grupo, v.col if rol == "campo" else v.name, v.nombre,
                  nodo if nodo in self.g.nodos else None, [p for p in todas if not _de_foto(p)],
                  pares_foto=[p for p in todas if _de_foto(p)])
        if self._comparable_activa():
            if rol == "producto" and variable in COMPARABLE:
                s.comp_producto, s.comp_campo = variable, COMPARABLE[variable]
            elif rol == "campo" and variable in COMPARABLE_INV:
                s.comp_producto, s.comp_campo = COMPARABLE_INV[variable], variable
        return s

    def _comparable_activa(self):
        """La pareja calibrada solo vale si hay recta y el estudio confirma la pareja."""
        return self.cal is not None and all(
            catalogo.pareja(c, p, self.pares) is True for p, c in COMPARABLE.items())

    def _serie(self, grupo, col, lote, o0=None, o1=None):
        """Fechas con dato del producto en el lote y la ventana: (ordinales, valores o None, fracción válida o None)."""
        if grupo == "clima":
            t = self._clima
        elif grupo == "modelo":
            t = self._mod.get((col, str(lote)))
        else:
            t = {"s2": self._s2, "s1": self._s1, "riego": self._riego}[grupo].get(str(lote))
        vacio = (np.zeros(0, dtype=np.int64), None, None)
        if t is None or not len(t):
            return vacio
        if grupo != "modelo":
            t = t[t[col].notna()]
        if o0 is not None:
            t = t[(t._o >= o0) & (t._o <= o1)]
        if not len(t):
            return vacio
        if grupo == "s2":
            return t._o.to_numpy(np.int64), t[col].to_numpy(np.float64), t.frac_valida.to_numpy(np.float64)
        return np.unique(t._o.to_numpy(np.int64)), None, None

    def _capturas(self, lote, estacion=""):
        e = self._enc
        if lote is not None and str(lote) != "clima":
            e = e[e.lote == str(lote)]
        if estacion:
            e = e[e.estacion == str(estacion)]
        return e

    def _resumen_campo(self, caps, var):
        """Lo anotado en campo de una variable del catálogo, con cada estación como unidad. None si no hay dato."""
        v = VAR[var]
        if v.col not in caps.columns:
            return None
        c = caps[caps[v.col].notna()]
        if not len(c):
            return None
        n_est, n_cap = int(c.estacion.nunique()), int(len(c))
        donde, nombre = _cuantos(n_est, "estación", "estaciones"), self._nombre_campo(v.col)
        base = {"variable": var, "tipo": v.tipo, "n_estaciones": n_est, "n_capturas": n_cap, "unidad": v.unit}
        if v.tipo == "num":
            x = float(c.groupby("estacion", sort=True)[v.col].mean().mean())
            return dict(base, valor=x, texto="%s %s%s en %s" % (
                nombre, catalogo_fmt(x, v.dec), "" if v.unit in ("índice", "fracción") else " " + v.unit, donde))
        if v.tipo == "bool":
            k = int((c.groupby("estacion", sort=True)[v.col].max() > 0).sum())
            return dict(base, valor="sí" if k else "no", estaciones_con_si=k,
                        texto="%s: sí en %d de %s" % (nombre, k, donde) if k else "%s: no en %s" % (nombre, donde))
        ult = c.sort_values(["estacion", "_o", "captura"], kind="stable").groupby("estacion", sort=True)[v.col].last()
        cuenta = np.bincount(ult.to_numpy().astype(int), minlength=len(v.cats))
        k = int(np.argmax(cuenta))                                    # en un empate, la primera del catálogo
        return dict(base, valor=v.cats[k], estaciones_con_valor=int(cuenta[k]),
                    texto="%s: %s en %d de %s" % (nombre, v.cats[k], int(cuenta[k]), donde))

    # -- verificación ----------------------------------------------------------
    def clasificar(self, variable):
        """Ruta de una variable sin mirar fechas: qué estados puede dar y con qué parejas."""
        s = self._resolver(variable)
        conf = [p for p in s.pares if p["confirma"]]
        if not s.pares:
            ruta, estados = SIN_PAREJA, [SIN_CAMPO]
        elif not conf:
            ruta, estados = "satelite_no_lo_ve", [NO_VERIFICABLE]
        elif s.comp_campo:
            ruta, estados = "por_valor", [CONFIRMADO, CONTRADICHO, SIN_CAMPO]
        else:
            ruta, estados = "solo_producto", [SIN_CAMPO]
        return {"variable": variable, "rol": s.rol, "grupo": s.grupo, "ruta": ruta, "estados": estados,
                "parejas": len(s.pares), "confirmadas": len(conf),
                "pareja_por_valor": "%s contra %s" % (s.comp_campo, s.comp_producto) if s.comp_campo else None,
                "confirma": sorted({(p["producto"] if s.rol == "campo" else p["campo"]) for p in conf}),
                "no_confirma": sorted({(p["producto"] if s.rol == "campo" else p["campo"])
                                       for p in s.pares if not p["confirma"]})}

    def verificar_parte(self, parte, debil=True):
        """Verifica una parte del marco de una pregunta (granja.preguntas.Parte)."""
        return self.verificar(parte.ent, parte.var, parte.d0, parte.d1, getattr(parte, "est", "") or "", debil)

    def verificar(self, lote, variable, f0=None, f1=None, estacion="", debil=True):
        """
        Verifica un dato contra el campo. f0 y f1 son fechas AAAA-MM-DD o índices de día (f1 por omisión es f0).
        Sin f0 (la salida de un modelo sin fecha) no hay empate en el tiempo. Con debil=False solo cuenta la
        evidencia principal (DIAS_PRINCIPAL). Devuelve una Verificacion.
        """
        s = self._resolver(variable)
        f0 = self._fecha(f0)
        f1 = self._fecha(f1) if f1 is not None else f0
        o0, o1 = (None, None) if f0 is None else (_ord(f0), _ord(f1))
        tope = DIAS_DEBIL if debil else DIAS_PRINCIPAL
        conf = [p for p in s.pares if p["confirma"]]
        vp = SIN_PAREJA if not s.pares else EN_GENERAL if conf else NO_CONFIRMADO
        caps_lote = self._capturas(lote, estacion)

        # 1. empate: capturas, fecha de dato más cercana y días que las separan
        if s.rol == "campo":
            # el dato es de campo: sus capturas son las de la ventana y el satélite es el que comprueba
            caps = caps_lote if o0 is None else caps_lote[(caps_lote._o >= o0) & (caps_lote._o <= o1)]
            serie = self._serie("s2", s.comp_producto or "ndvi", lote) if str(lote) in self._s2 else \
                (np.zeros(0, dtype=np.int64), None, None)
        else:
            caps = caps_lote
            grupo = "s2" if s.comp_producto else s.grupo
            serie = self._serie(grupo, s.comp_producto or s.col, lote, o0, o1) if o0 is not None else \
                (np.zeros(0, dtype=np.int64), None, None)
        fechas, vals, frac = serie
        caps = caps.copy()
        if len(fechas) and len(caps):
            idx, dd = _cercana(fechas, caps._o.to_numpy())
            caps["_i"], caps["_d"] = idx, dd
        else:
            caps["_i"], caps["_d"] = -1, np.iinfo(np.int32).max
        cerca = caps[caps._d <= tope]
        if s.rol != "campo":
            caps = cerca                       # de un producto solo cuentan las capturas cercanas a su dato

        # 2. estado
        kw = {"valor_satelite": None, "valor_producto": None, "valor_campo": None, "diferencia": None,
              "tolerancia": None, "unidad": None, "pareja": None, "fuerza": None}
        del_lote = {}
        usadas = caps
        dato_campo = []
        if not s.pares:
            estado, nivel, motivo = SIN_CAMPO, NINGUNO, "sin_pareja"
        elif not conf:
            estado, nivel, motivo = NO_VERIFICABLE, NINGUNO, "satelite_no_lo_ve"
            if s.rol == "campo":
                dato_campo = [self._resumen_campo(caps, s.variable)]
            else:
                vistos = [v.name for v in VAR.values() if v.grupo == "encuesta"
                          and any(p["campo"] in (v.name, v.col) for p in s.pares)]
                dato_campo = [self._resumen_campo(cerca, v) for v in vistos]
        else:
            # la pareja comparable: el dato de campo y el producto en el polígono de la misma estación ese día
            # (la tabla ya empatada). El valor del lote va a la evidencia
            col, pcol = (VAR[s.comp_campo].col, s.comp_producto) if s.comp_campo else (None, None)
            hay = col is not None and vals is not None and {col, pcol} <= set(cerca.columns)
            comp = cerca[cerca[col].notna() & cerca[pcol].notna()] if hay else cerca.iloc[0:0]
            if len(comp):
                fuerza = PRINCIPAL if (comp._d <= DIAS_PRINCIPAL).any() else DEBIL
                comp = comp[comp._d <= (DIAS_PRINCIPAL if fuerza == PRINCIPAL else DIAS_DEBIL)]
                t = pd.DataFrame({"estacion": comp.estacion.to_numpy(), "producto": comp[pcol].to_numpy(np.float64),
                                  "lote": vals[comp._i.to_numpy()], "campo": comp[col].to_numpy(np.float64)})
                t["satelite"] = self.cal.estimar(t.producto)
                u = t.groupby("estacion", sort=True)[["producto", "lote", "satelite", "campo"]].mean()
                v_sat, v_campo, v_prod = float(u.satelite.mean()), float(u.campo.mean()), float(u.producto.mean())
                del_lote = {"producto_del_lote": float(u.lote.mean()),
                            "lote_menos_estaciones": float(u.lote.mean()) - v_prod}
                dif, tol = v_sat - v_campo, float(self.cal.tolerancia)
                estado = CONFIRMADO if abs(dif) <= tol else CONTRADICHO
                nivel, motivo = VALOR, "valores_coinciden" if estado == CONFIRMADO else "valores_no_coinciden"
                kw.update(valor_satelite=v_sat, valor_producto=v_prod, valor_campo=v_campo, diferencia=dif,
                          tolerancia=tol, unidad=VAR[s.comp_campo].unit, fuerza=fuerza,
                          pareja={"campo": s.comp_campo, "producto": s.comp_producto,
                                  "relacion": "campo = %.4f + %.4f · %s, entre 0 y 1" % (
                                      self.cal.intercepto, self.cal.pendiente, s.comp_producto),
                                  "error_medido": self.cal.error, "n_del_estudio": self.cal.n,
                                  "regla": "tolerancia = %g · √(π/2) · error medio absoluto" % K_SIGMA,
                                  "fuente": self.cal.fuente})
                usadas = comp
                dato_campo = [self._resumen_campo(comp, s.comp_campo)]
            else:
                estado, nivel = SIN_CAMPO, PRODUCTO
                motivo = "sin_capturas_cercanas" if s.comp_campo else "sin_relacion_calibrada"
                if s.rol == "campo":
                    dato_campo = [self._resumen_campo(caps, s.variable)]
        dato_campo = [x for x in dato_campo if x]
        if nivel != VALOR and dato_campo:
            kw["valor_campo"] = dato_campo[0]["valor"]         # lo anotado, aunque no se compare con nada
        if kw["fuerza"] is None and len(usadas) and (usadas._d <= tope).any():
            kw["fuerza"] = PRINCIPAL if (usadas._d <= DIAS_PRINCIPAL).any() else DEBIL

        # 3. evidencia y textos
        ev = self._evidencia(s, usadas, fechas, frac, tope)
        ev.update(del_lote)
        r = Verificacion(lote=None if lote is None else str(lote), variable=variable, f0=f0, f1=f1,
                         estacion=str(estacion or ""), estado=estado, nivel=nivel, motivo=motivo,
                         veredicto_producto=vp, dato_campo=dato_campo, evidencia=ev, **kw)
        linea, frase, detalle = self._textos(s, r)
        try:
            tokens = int(self.contador.count(linea + "\n"))
        except Exception:                      # sin tokenizador a la mano el estado no cambia
            tokens = None
        return Verificacion(**dict(r.__dict__, linea=linea, frase=frase, detalle=detalle, tokens=tokens))

    def _evidencia(self, s, usadas, fechas, frac, tope):
        ev = {"imagen": None, "captura_cercana": None, "dias_imagen_captura": None, "n_capturas": int(len(usadas)),
              "n_estaciones": int(usadas.estacion.nunique()) if len(usadas) else 0, "geometria": None,
              "tolerancia_de_tiempo": {"principal": DIAS_PRINCIPAL, "debil": DIAS_DEBIL, "usada": tope}}
        con = usadas[usadas._d <= tope] if len(usadas) else usadas
        if len(con):
            c = con.sort_values(["_d", "_o", "estacion", "captura"], kind="stable").iloc[0]
            o = int(fechas[int(c._i)])
            ev["captura_cercana"] = {"estacion": str(c.estacion), "fecha": _iso(c._o), "dias": int(c._d)}
            ev["dias_imagen_captura"] = {"min": int(con._d.min()), "max": int(con._d.max())}
            n_fechas = int(con._i.nunique())
            if frac is not None:
                ev["imagen"] = {"fecha": _iso(o), "frac_valida": float(frac[int(c._i)]), "escenas_usadas": n_fechas}
            else:
                ev["fecha_del_dato"] = {"fecha": _iso(o), "fechas_usadas": n_fechas}
        if self.geo is not None and len(usadas):
            ok = [self.geo.get(int(c)) for c in usadas.captura]
            ev["geometria"] = {"comprobadas": int(sum(x is not None for x in ok)),
                               "coinciden": int(sum(x is True for x in ok))}
        # qué no distingue el satélite: las parejas que el estudio no confirmó
        if s.rol == "campo":
            ev["no_lo_ve"] = sorted({self._nombre_producto(p["producto"]) for p in s.pares if not p["confirma"]})
            ref = [p for p in catalogo.parejas_de(s.comp_producto, self.pares) if not _de_foto(p)] \
                if s.comp_producto else []
        else:
            ev["no_lo_ve"] = []
            ref = s.pares
        # causas que el satélite no distingue: lo que el campo anotó y ninguna pareja confirmó. El verdor de la
        # foto no es una causa
        si = {self._nombre_campo(p["campo"]) for p in ref if p["confirma"]}
        ev["no_distingue"] = [x for x in dict.fromkeys(self._nombre_campo(p["campo"]) for p in ref
                                                       if not p["confirma"]) if x not in si and x != "verdor de la foto"]
        ev["confirma_en_general"] = list(dict.fromkeys(
            (self._nombre_producto(p["producto"]) if s.rol == "campo" else self._nombre_campo(p["campo"]))
            for p in s.pares if p["confirma"]))
        ev["parejas"] = [{"campo": p["campo"], "producto": p["producto"], "confirma": bool(p["confirma"]),
                          "medida": p.get("medida"), "n": p.get("n"), "fuente": p.get("fuente")} for p in s.pares]
        ev["campo_contra_foto"] = [{"campo": p["campo"], "producto": p["producto"], "confirma": bool(p["confirma"])}
                                   for p in s.pares_foto]
        if s.nodo is not None:
            d = self.g.eslabon_debil(s.nodo)
            ev["procedencia"] = self.g.procedencia(s.nodo)
            ev["eslabon_debil"] = None if d["nodo"] is None else {
                "nodo": d["nodo"], "nombre": self.g.nodos[d["nodo"]]["nombre"], "valor": d["valor"],
                "medida": d["medida"], "ciega": d["ciega"]}
            if s.rol == "modelo":
                e = self.g.explicar(s.nodo)
                ev["cadena_sin_confirmar"] = [self.g.nodos[v]["nombre"] for v in e["no_confirmados"]]
        else:
            ev["procedencia"], ev["eslabon_debil"] = None, None
        return ev

    def _textos(self, s, r):
        """(línea para el contexto del LLM, frase para el usuario, frases de evidencia con que cierra la frase)."""
        ev, et = r.evidencia, ETIQUETA[r.estado]
        campo = " ".join(_mayus(x["texto"]) + "." for x in r.dato_campo)
        debil = ""
        if r.fuerza == DEBIL and ev["dias_imagen_captura"]:
            debil = " Evidencia débil: %s." % _cuantos(ev["dias_imagen_captura"]["min"], "día", "días")
        quien = "ese modelo" if s.rol == "modelo" else s.nombre if s.rol == "producto" else \
            VAR[s.comp_producto].nombre if s.comp_producto else None
        cierre = " %s no distingue %s." % (_mayus(quien), _lista(ev["no_distingue"])) \
            if quien and ev["no_distingue"] else ""
        det = ""
        if ev["captura_cercana"]:
            c = ev["captura_cercana"]
            if ev["imagen"]:
                det = " Imagen del %s con %d %% de píxeles válidos." % (
                    ev["imagen"]["fecha"], round(100 * ev["imagen"]["frac_valida"]))
            det += " Captura más cercana: estación %s el %s, %s." % (c["estacion"], c["fecha"], _dias(c["dias"]))
        if r.nivel == VALOR:
            v, p = VAR[s.comp_campo], VAR[s.comp_producto]
            ne = _cuantos(ev["n_estaciones"], "estación", "estaciones")
            vs, vc = catalogo_fmt(r.valor_satelite, v.dec), catalogo_fmt(r.valor_campo, v.dec)
            tol = catalogo_fmt(r.tolerancia, v.dec)
            manda = " Manda el campo." if r.estado == CONTRADICHO else ""
            nombre = self._nombre_campo(v.col)
            linea = "Verificación: %s. Campo: %s %s en %s. Satélite: %s. Tolerancia %s.%s%s" % (
                et, nombre, vc, ne, vs, tol, manda, debil)
            frase = ("%s Campo: %s %s en %s. Satélite en esas estaciones: %s %s, que equivale a %s %s. "
                     "Diferencia %s, tolerancia %s.%s") % (
                "El campo lo confirma." if r.estado == CONFIRMADO else "El campo lo contradice.", nombre, vc, ne,
                p.name.upper(), catalogo_fmt(r.valor_producto, p.dec), v.name, vs,
                catalogo_fmt(abs(r.diferencia), v.dec), tol, manda)
            return linea, frase + det + debil + cierre, (det + debil + cierre).strip()
        if r.estado == NO_VERIFICABLE:
            if s.rol == "campo":
                que = "El satélite no ve %s a 10 m. Es dato de campo." % s.nombre
            elif s.rol == "modelo":
                que = "El campo no confirma lo que da el modelo de %s." % s.nombre
            else:
                que = "El campo no confirma lo que mide %s." % s.nombre
            cerca = campo if campo else "Sin dato de campo cercano."
            uno = _mayus(r.dato_campo[0]["texto"]) + "." if campo else cerca      # la línea lleva un solo resumen
            linea = "Verificación: %s. %s %s%s" % (et, que, uno, debil)
            fin = det + debil + (cierre if s.rol != "campo" else "")
            return linea, "No se puede verificar por satélite. %s %s%s" % (que, cerca, fin), fin.strip()
        mas = ""
        if r.motivo == "sin_pareja":
            que = "Esta variable no tiene pareja de campo."
            if ev.get("cadena_sin_confirmar"):
                mas = " En su cadena el campo no confirma %s." % _lista(ev["cadena_sin_confirmar"])
        elif r.motivo == "sin_capturas_cercanas":
            que = "No hay %s a %d días o menos. El estudio confirma la pareja en general." % (
                self._nombre_campo(VAR[s.comp_campo].col), DIAS_DEBIL)
        else:
            que = "Sin comparación por valor. El estudio confirma la relación en general."
            mas = " La confirma con %s." % _lista(ev["confirma_en_general"], "y")
        linea = "Verificación: %s. %s" % (et, que)
        frase = "Sin verificación de campo para este valor. %s%s%s%s" % (
            que, mas, (" " + campo) if campo and s.rol == "campo" else "", cierre)
        return linea, frase, cierre.strip()

    # -- casos reales para medir ----------------------------------------------
    def variables(self):
        """Variables del catálogo y modelos con salidas, en orden."""
        return list(VAR) + ["modelo:%s" % m for m in sorted({k[0] for k in self._mod})]

    def casos(self, variables=None, lotes=None, margen=DIAS_DEBIL):
        """
        Casos (lote, variable, fecha) con los datos cargados, en orden fijo. De un producto o un modelo: cada
        fecha con dato de cada lote entre la primera captura menos `margen` días y la última más `margen`.
        De una variable de campo: cada lote y día con capturas. Del clima: cada día del periodo, sin lote.
        """
        if not len(self._enc):
            return []
        o0, o1 = int(self._enc._o.min()) - margen, int(self._enc._o.max()) + margen
        out = []
        for var in (variables or self.variables()):
            s = self._resolver(var)
            if s.rol == "campo":
                col = s.col
                e = self._enc[self._enc[col].notna()] if col in self._enc.columns else self._enc.iloc[0:0]
                for (lote, o), _ in e.groupby(["lote", "_o"], sort=True):
                    if lotes is None or lote in lotes:
                        out.append((str(lote), var, _iso(o)))
                continue
            if s.grupo == "clima":
                out += [(None, var, _iso(o)) for o in self._serie("clima", s.col, None, o0, o1)[0]]
                continue
            for lote in (lotes or self.lotes):
                grupo = "s2" if s.comp_producto else s.grupo
                out += [(lote, var, _iso(o)) for o in self._serie(grupo, s.comp_producto or s.col, lote, o0, o1)[0]]
        return out


def catalogo_fmt(x, dec):
    """Número con los decimales de su variable."""
    return "%.*f" % (int(dec), float(x))


# ----------------------------------------------------------------------
# respuesta final: el verificador de v10 más el estado de campo
# ----------------------------------------------------------------------
def combinar(vs):
    """
    Estado de una respuesta con varias partes (una diferencia, un cociente o un ranking), en este orden:
    contradicho si alguna parte lo está. confirmado si todas lo están. no_verificable_por_satelite si todas lo
    son. Si no, sin_campo. Devuelve (estado, índice de la parte que decide).
    """
    vs = list(vs)
    if not vs:
        return None, None
    estados = [v.estado for v in vs]
    if CONTRADICHO in estados:
        return CONTRADICHO, estados.index(CONTRADICHO)
    if all(e == CONFIRMADO for e in estados):
        return CONFIRMADO, 0
    if all(e == NO_VERIFICABLE for e in estados):
        return NO_VERIFICABLE, 0
    return SIN_CAMPO, next(i for i, e in enumerate(estados) if e != CONFIRMADO)


def aplicar(pred, exp, ver):
    """
    Respuesta final con su estado. Extiende ctxopt.verify.apply sin tocarlo.

      pred   respuesta del LLM
      exp    resultado de la herramienta que estuvo en el contexto (tool_answer de la selección), o None
      ver    Verificacion de la parte de la pregunta, una lista (una por parte) o None si no se verificó

    Primero ctxopt.verify.apply compara la respuesta del LLM con la herramienta (igual, corregida o sin_calculo).
    Después se pega el estado de campo. Con varias partes el estado es el de `combinar` y los textos son los de la
    parte que decide. Devuelve un diccionario:
      respuesta         la de ctxopt.verify.apply: la que se califica contra la referencia
      estado_calculo    sin_calculo, igual o corregida
      estado            el de la verificación (None si no hubo)
      nivel, fuerza     de la verificación
      manda             "campo" si el campo contradice al dato o si el satélite no lo ve y hay dato de campo.
                        Si no, "herramienta" o "llm"
      dato_campo        lo anotado en campo que respalda o sustituye (lista de resúmenes)
      marca             etiqueta corta del estado
      partes            estado de cada parte
      texto             respuesta final en una frase para el usuario. Si está contradicho empieza con el dato de
                        campo y lo marca
    """
    final, est_calc = _verify.apply(pred, exp)
    base = "herramienta" if est_calc != _verify.SIN_CALCULO else "llm"
    vs = [] if ver is None else list(ver) if isinstance(ver, (list, tuple)) else [ver]
    if not vs:
        return {"respuesta": final, "estado_calculo": est_calc, "estado": None, "nivel": None, "fuerza": None,
                "manda": base, "dato_campo": [], "marca": None, "partes": [],
                "texto": "Respuesta: %s." % _texto(final)}
    estado, k = combinar(vs)
    ver = vs[k]
    campo = list(ver.dato_campo)
    manda = "campo" if estado == CONTRADICHO or (estado == NO_VERIFICABLE and campo) else base
    if estado == CONTRADICHO:
        dec = VAR[ver.pareja["campo"]].dec
        texto = ("Contradicho por el campo. Dato de campo: %s. El satélite da %s %s ahí, que equivale a %s %s. "
                 "Diferencia %s, tolerancia %s. Manda el campo. Respuesta calculada: %s. %s") % (
            campo[0]["texto"], ver.pareja["producto"].upper(),
            catalogo_fmt(ver.valor_producto, VAR[ver.pareja["producto"]].dec), ver.pareja["campo"],
            catalogo_fmt(ver.valor_satelite, dec), catalogo_fmt(abs(ver.diferencia), dec),
            catalogo_fmt(ver.tolerancia, dec), _texto(final), ver.detalle)
        texto = texto.strip()
    elif len({v.estado for v in vs}) > 1:                  # varias partes y no todas en el mismo estado
        texto = "Respuesta: %s. Sin verificación de campo para toda la respuesta: %d de %d partes confirmadas." % (
            _texto(final), sum(v.estado == CONFIRMADO for v in vs), len(vs))
    else:
        texto = "Respuesta: %s. %s" % (_texto(final), ver.frase)
    return {"respuesta": final, "estado_calculo": est_calc, "estado": estado, "nivel": ver.nivel,
            "fuerza": ver.fuerza, "manda": manda, "dato_campo": campo, "marca": ETIQUETA[estado],
            "partes": [v.estado for v in vs], "texto": texto}


def _texto(x):
    if isinstance(x, dict):
        return ", ".join("%s %s" % (k, v) for k, v in x.items())
    return "sin respuesta" if x is None else str(x)


# ----------------------------------------------------------------------
# armado con los datos reales
# ----------------------------------------------------------------------
def comprobar_geometria(encuesta, granja_dir=None):
    """
    {captura: True o False}: si la geometría pone la captura en el lote que le da la tabla. Se usa el lote que
    contiene al punto y, si cae en un camino o un lindero, el más cercano. None si faltan los polígonos o los
    puntos. Lee solo objectid, lon y lat de la tabla de registros.
    """
    from . import geometria
    d = granja_dir or datos.granja_dir()
    ruta = os.path.join(d, *RUTA_REGISTROS)
    if not geometria.hay_datos(d) or not os.path.exists(ruta):
        return None
    pts = pd.read_csv(ruta, usecols=["objectid", "lon", "lat"]).dropna()
    campo = geometria.cargar(d)
    lote_de = dict(zip(encuesta.captura.astype(int), encuesta.lote.astype(str)))
    out = {}
    for oid, lon, lat in zip(pts.objectid.astype(int), pts.lon, pts.lat):
        if oid in lote_de:
            a = campo.asignar(float(lon), float(lat))
            out[oid] = (a["lote"] or a["lote_cercano"]) == lote_de[oid]
    return out


def leer_modelos(ruta=None):
    """data/granja/modelos_salidas.csv como DataFrame, o None si no existe."""
    ruta = ruta or MODELOS_CSV
    if not os.path.exists(ruta):
        return None
    return pd.read_csv(ruta, usecols=["modelo", "lote", "fecha"], dtype=str)


def abrir(granja_dir=None, con_geometria=True, contador=None):
    """Verificador con los datos reales de GRANJA_DIR. FileNotFoundError si no están."""
    d = granja_dir or datos.granja_dir()
    D, crudos = datos.preparar(d)
    pares = catalogo.parejas(crudos.get("validacion"))
    geo = comprobar_geometria(D.encuesta, d) if con_geometria else None
    return Verificador(D, pares, calibracion=leer_calibracion(d), modelos=leer_modelos(), geo=geo,
                       contador=contador)


def disponible(granja_dir=None):
    d = granja_dir or datos.granja_dir()
    return datos.disponible(d) and os.path.exists(os.path.join(d, *RUTA_VALIDACION))
