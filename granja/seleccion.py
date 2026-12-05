# -*- coding: utf-8 -*-
"""
Selección de contexto del dominio granja, por método (como ctxopt/pipeline.py):

  full         volcado completo sin optimizar: todas las variables de las entidades de la pregunta, en la
               ventana de la pregunta, a resolución nativa (escena, pasada, día, riego, captura).
  uniform      el mismo alcance reducido de forma uniforme al resumen de cada mes, sin mirar la pregunta.
  greedy       mismas utilidades y restricciones que la DP, por razón utilidad/costo (ctxopt.baselines.greedy).
  dp           DP de mochila con precedencia en árbol (ctxopt.knapsack), sin herramienta.
  greedy_tool  greedy con las opciones de cálculo.
  dp_tool      DP con las opciones de cálculo.

`select(method, arbol, q, B, tool=(Ejecutor, TokenCounter))` devuelve, como pipeline.select: "text" (el
contexto), "tokens" (suma de costos de lo elegido), "time_s", "opts", "opt_nodes" (nodo de cada opción
elegida), "util", "hash" y "tool_answer" (lo que determinan las líneas de cálculo elegidas, con el redondeo que
muestran; None si no se eligió ninguna o el método no usa herramienta). full y uniform no usan presupuesto.

`select_stepped` es el presupuesto por niveles de v10: resuelve con el nivel más chico y sube solo si el
resultado completo de la herramienta todavía no cabe.

`abrir()` arma todo el dominio con los datos de GRANJA_DIR y `abrir_sintetico()` con datos inventados.

El Motor también trae el verificador de campo (`Motor.verificador`, granja/verificacion.py) armado con sus mismas
tablas, y las preguntas de la familia verificacion (`preguntas(con_verificacion=True)`). En esa familia la línea
de verificación es la herramienta y va en el contexto. En las demás el estado no gasta tokens: sale de
`Motor.verificaciones(q)` y se pega a la respuesta final con verificacion.aplicar.
"""
import hashlib
import os
import time

import numpy as np

from ctxopt import baselines, knapsack
from ctxopt.utility import W_RED

from . import catalogo, datos, herramientas, preguntas
from .arbol import R_HDR, R_MES, R_VAL, ArbolGranja
from .utilidad import utilidad

METODOS = ["full", "uniform", "greedy", "dp", "greedy_tool", "dp_tool"]
CON_HERRAMIENTA = ("greedy_tool", "dp_tool")
NIVELES = (128, 256, 512, 1024, 2048)
CACHE = os.path.join(datos.RAIZ, "results", "cache")
RECTA_SINTETICA = (-0.5, 1.5, 0.1)        # recta inventada de cobertura contra NDVI, para los datos inventados


def alcance(arbol, q, uniforme=False):
    """Opciones de full (valores) o uniform (resúmenes de mes): entidades y ventana de la pregunta."""
    ents = [arbol.ent_index[p.ent] for p in q.parts if p.ent in arbol.ent_index]
    con_fecha = [p for p in q.parts if p.d0 >= 0]
    lo = min((p.d0 for p in con_fecha), default=0)
    hi = max((p.d1 for p in con_fecha), default=arbol.nd - 1)
    en_ent = np.isin(arbol.opt_ent, ents)
    sel = np.zeros(arbol.N, dtype=bool)
    sel[0] = True
    sel |= (arbol.opt_res == R_HDR) & en_ent
    if uniforme:
        sel |= (arbol.opt_res == R_MES) & en_ent & (arbol.opt_d1 >= lo) & (arbol.opt_d0 <= hi)
    else:
        hojas = (arbol.opt_res == R_VAL) & en_ent & (arbol.opt_d0 >= lo) & (arbol.opt_d1 <= hi)
        sel |= hojas
        sel[arbol.opt_ptr[np.unique(arbol.parent[arbol.opt_node[hojas]])]] = True      # etiqueta de su mes
    return [int(o) for o in np.flatnonzero(sel)]


def utilidad_herramienta(arbol, q, tool, rel=None):
    """Utilidad y opciones de cálculo de dp_tool y greedy_tool: (u, extra de reduce_instance, y textos, nodos,
    costos y si cierran de las opciones de cálculo, con id global negativo)."""
    calc = herramientas.opciones_calculo(arbol, q.op, q.parts, tool[0], tool[1])
    # con el cálculo exacto los datos pedidos son redundantes (W_RED) y lo relacionado no entra
    u = utilidad(arbol, q, rel=None if calc else rel)
    if calc:
        u = np.rint(u * W_RED).astype(np.int64)
    ext, texto, nodo, costo, cierran = {}, {}, {}, {}, {}
    for k, (i, text, c, uu, cierra) in enumerate(calc):
        g = -(k + 1)
        ext.setdefault(i, []).append((g, c, uu, cierra))
        texto[g], nodo[g], costo[g], cierran[g] = text, i, c, cierra
    return u, ext, texto, nodo, costo, cierran


def select(method, arbol, q, B=None, tool=None, theta=None, rel=None, curve=False):
    """Selección de contexto de una pregunta con un método y un presupuesto B (tokens)."""
    t0 = time.perf_counter()
    extra = {"tool_answer": None}
    if method in CON_HERRAMIENTA:
        u, ext, calc_text, calc_node, calc_cost, calc_close = utilidad_herramienta(arbol, q, tool, rel)
        respuesta, cuales = tool[0].ultima, list(tool[0].cuales)
        inst, _ = knapsack.reduce_instance(arbol, u, B, extra=ext)
        b_used = B
        t1 = time.perf_counter()
        if theta is not None and method == "dp_tool":
            rc = knapsack.solve(inst, B, curve=True)
            b_used = knapsack.min_budget(rc["curve_util"], rc["curve_cost"], theta)[0]
            inst, _ = knapsack.reduce_instance(arbol, u, b_used, extra=ext)
        r = knapsack.solve(inst, b_used) if method == "dp_tool" else baselines.greedy(inst, b_used)
        opts = r["opts"]
        lines = sorted((calc_node[o] if o < 0 else int(arbol.opt_node[o]), o) for o in opts)
        body = "\n".join(calc_text[o] if o < 0 else arbol.opt_text[o] for _, o in lines).split("\n") if opts else []
        # el resultado de la herramienta va al final del contexto, junto a la pregunta
        text = "\n".join([x for x in body if not x.startswith(herramientas.PREFIJOS)] +
                         [x for x in body if x.startswith(herramientas.PREFIJOS)])
        tokens = sum(calc_cost[o] if o < 0 else int(arbol.opt_cost[o]) for o in opts)
        elegidas = {cuales[-o - 1] for o in opts if o < 0}
        extra.update({"reduce_s": t1 - t0, "solve_s": r["time_s"], "b_used": int(b_used), "util": r["util"],
                      "n": inst.n, "N": inst.N, "calc_offered": len(calc_text),
                      "opt_nodes": [calc_node[o] if o < 0 else int(arbol.opt_node[o]) for o in opts],
                      "closed_nodes": [calc_node[o] for o in opts if o < 0 and calc_close[o]],
                      "calc_chosen": int(sum(o < 0 for o in opts)),
                      "tool_answer": herramientas.resultado_mostrado(q.op, q.parts, *respuesta, elegidas)
                      if elegidas else None})
    elif method in ("dp", "greedy"):
        u = utilidad(arbol, q, rel=rel)
        inst, _ = knapsack.reduce_instance(arbol, u, B)
        t1 = time.perf_counter()
        r = knapsack.solve(inst, B, curve=curve) if method == "dp" else baselines.greedy(inst, B)
        if curve and method == "dp" and "curve_util" in r:
            extra["curve_util"], extra["curve_cost"] = r["curve_util"], r["curve_cost"]
        opts = r["opts"]
        text, tokens = arbol.render(opts), arbol.cost_of(opts)
        extra.update({"reduce_s": t1 - t0, "solve_s": r["time_s"], "util": r["util"], "n": inst.n, "N": inst.N})
    elif method in ("full", "uniform"):
        opts = alcance(arbol, q, uniforme=method == "uniform")
        text, tokens = arbol.render(opts), arbol.cost_of(opts)
        extra["util"] = int(utilidad(arbol, q)[opts].sum())      # bajo el mismo modelo, solo como referencia
    else:
        raise ValueError(method)
    extra.setdefault("opt_nodes", [int(arbol.opt_node[o]) for o in opts])
    extra.setdefault("closed_nodes", [])
    return {"method": method, "B": B, "opts": opts, "text": text, "tokens": int(tokens),
            "time_s": time.perf_counter() - t0, "hash": hashlib.sha1(text.encode()).hexdigest()[:16], **extra}


def respuesta_completa(sel):
    """True si las líneas de cálculo elegidas determinan la respuesta completa de la pregunta."""
    return sel.get("tool_answer") is not None


def select_stepped(arbol, q, tool, niveles=NIVELES, method="dp_tool"):
    """
    Presupuesto por niveles: se resuelve con el nivel más chico y se sube al siguiente solo si el resultado
    completo de la herramienta todavía no cabe. Devuelve la selección del primer nivel en que cabe (con "B" y
    "level"), o la del último si la herramienta no puede calcular la respuesta. Se decide antes de llamar al LLM.
    """
    sel = None
    for k, B in enumerate(niveles):
        sel = select(method, arbol, q, B, tool=tool)
        sel["level"] = k
        if respuesta_completa(sel):
            break
    return sel


# ----------------------------------------------------------------------
class Motor:
    """Todo el dominio armado: datos, árbol, ejecutor y contador de tokens."""

    def __init__(self, D, crudos, contador=None, cache_dir=None, modelos_csv=None, modelos_json=None,
                 granja_dir=None, datos_dir=None, fotos_json=None, recta=None):
        """fotos_json: parejas del estudio de fotos (por omisión, results/granja/veredictos_fotos.json).
        recta: (intercepto, pendiente, error) de la cobertura contra el NDVI. Por omisión se lee de granja_dir."""
        from ctxopt.tokens import TokenCounter
        self.datos, self.crudos = D, crudos
        self.contador = contador or TokenCounter()
        self.arbol = ArbolGranja(D, self.contador, cache_dir=cache_dir)
        self.modelos_csv = modelos_csv or herramientas.MODELOS_CSV
        self.granja_dir, self.datos_dir = granja_dir or datos.granja_dir(), datos_dir or datos.DESTINO
        self.fotos_json, self.recta = fotos_json, recta
        filas, self.catalogo_modelos = herramientas.leer_modelos(self.modelos_csv, modelos_json)
        self._verificador, self._ref_verif = None, None
        self.ejecutor = herramientas.Ejecutor(self.arbol, filas, self.catalogo_modelos,
                                              verificador=lambda: self.verificador, sector=D.sector)
        self.tool = (self.ejecutor, self.contador)

    @property
    def verificador(self):
        """Verificador de campo con las mismas tablas del Motor. Se arma la primera vez que se pide."""
        if self._verificador is None:
            from . import verificacion
            pares = catalogo.parejas(self.crudos.get("validacion"), self.fotos_json)
            if self.recta is None:
                cal = verificacion.leer_calibracion(self.granja_dir)
                geo = verificacion.comprobar_geometria(self.datos.encuesta, self.granja_dir)
            else:
                cal, geo = verificacion.Calibracion(*self.recta, fuente="la que se pasó al Motor"), None
            self._verificador = verificacion.Verificador(
                self.datos, pares, calibracion=cal, modelos=verificacion.leer_modelos(self.modelos_csv), geo=geo,
                contador=self.contador)
        return self._verificador

    def verificaciones(self, q):
        """Verificación de campo de cada parte de la pregunta (no gasta tokens: sale de las tablas)."""
        return [self.ejecutor.verificacion(p) for p in q.parts]

    def preguntas(self, cual="diseno", por_familia=10, abrir_ciega=False, con_modelos=True, con_verificacion=False):
        """Preguntas canónicas del conjunto. Las de modelos entran solo si existe modelos_salidas.csv. Las de
        verificación se piden con con_verificacion=True."""
        qs = preguntas.conjunto(self.crudos, cual, por_familia, abrir_ciega)
        if con_modelos:
            qs += self.preguntas_modelos(cual, por_familia, abrir_ciega)
        if con_verificacion:
            qs += self.preguntas_verificacion(cual, por_familia, abrir_ciega)
        return qs

    def referencia_verificacion(self):
        """Referencia del estado de verificación: pandas sobre las tablas de origen (preguntas.ReferenciaVerif)."""
        if self._ref_verif is None:
            self._ref_verif = preguntas.ReferenciaVerif(self.crudos, self.granja_dir, self.fotos_json, self.recta)
        return self._ref_verif

    def preguntas_verificacion(self, cual="diseno", por_familia=10, abrir_ciega=False):
        """Familia verificacion: los casos salen del verificador y la respuesta, de la referencia con pandas."""
        casos, ref = self.verificador.casos(), self.referencia_verificacion()

        def gen(semilla, prefijo, excluir=()):
            return preguntas.generar_verificacion(casos, ref, semilla, por_familia, excluir, prefijo)
        diseno = gen(preguntas.SEMILLA_DISENO, "gd")
        if cual == "diseno":
            return diseno
        if cual != "ciega" or not abrir_ciega:
            raise RuntimeError("la semilla ciega se corre una sola vez, con el código congelado (abrir_ciega=True)")
        return gen(preguntas.SEMILLA_CIEGA, "gc", {preguntas.clave(q.op, q.parts) for q in diseno})

    def preguntas_modelos(self, cual="diseno", por_familia=10, abrir_ciega=False):
        def gen(semilla, prefijo, excluir=()):
            return preguntas.generar_modelos(self.crudos, self.modelos_csv, self.granja_dir, self.datos_dir,
                                             semilla, por_familia, excluir, prefijo)
        diseno = gen(preguntas.SEMILLA_DISENO, "gd")
        if cual == "diseno":
            return diseno
        if cual != "ciega" or not abrir_ciega:
            raise RuntimeError("la semilla ciega se corre una sola vez, con el código congelado (abrir_ciega=True)")
        return gen(preguntas.SEMILLA_CIEGA, "gc", {preguntas.clave(q.op, q.parts) for q in diseno})

    def pendientes(self):
        """Familias que todavía no se pueden generar y por qué."""
        p = dict(preguntas.PENDIENTES)
        if not herramientas.modelos_disponibles(self.modelos_csv):
            p.update({f: "salida de modelo: espera data/granja/modelos_salidas.csv" for f in preguntas.FAMILIAS_MODELO})
        return p

    def select(self, method, q, B=None, **kw):
        return select(method, self.arbol, q, B, tool=self.tool, **kw)

    def select_stepped(self, q, niveles=NIVELES, method="dp_tool"):
        return select_stepped(self.arbol, q, self.tool, niveles, method)


def abrir(granja_dir=None, cache_dir=CACHE, **kw):
    """En este repo el campo es el rancho ficticio de granja/rancho_ficticio.py: datos simulados, sin archivos
    privados, sin modelos externos y sin fotos."""
    from . import rancho_ficticio
    crudos = rancho_ficticio.crudos()
    kw.setdefault("modelos_csv", os.path.join(datos.RAIZ, "no", "existe.csv"))
    kw.setdefault("modelos_json", os.path.join(datos.RAIZ, "no", "existe.json"))
    kw.setdefault("fotos_json", os.path.join(datos.RAIZ, "no", "existe.json"))
    kw.setdefault("recta", rancho_ficticio.RECTA)
    return Motor(datos.derivar(crudos), crudos, cache_dir=cache_dir, **kw)


def abrir_sintetico(semilla=0, **kw):
    """Dominio con datos inventados (sin datos privados, sin archivos)."""
    crudos = datos.crudos_sinteticos(semilla)
    kw.setdefault("modelos_csv", os.path.join(datos.RAIZ, "no", "existe.csv"))
    kw.setdefault("modelos_json", os.path.join(datos.RAIZ, "no", "existe.json"))
    kw.setdefault("fotos_json", os.path.join(datos.RAIZ, "no", "existe.json"))
    kw.setdefault("recta", RECTA_SINTETICA)
    return Motor(datos.derivar(crudos), crudos, **kw)
