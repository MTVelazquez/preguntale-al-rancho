# -*- coding: utf-8 -*-
"""
Entrada única del rancho: responder(texto, hoy=None).

  pregunta -> enrutador (rancho/ruta.py) -> motor de la parte del rancho que toca -> respuesta verificada

  campo        granja.consenso.responder: dos analizadores con consenso, DP con herramienta por niveles,
               Qwen3-1.7B, verificador del cálculo y estado de campo (satélite contra campo).
  invernadero  ctxopt: analizador por reglas y Qwen3 con LoRA, consenso de v11 (comprobaciones del marco y, si no
               deciden, el margen de confianza de Qwen3), DP con herramienta por niveles, Qwen3-1.7B y verificador.

Los dos motores comparten la DP (ctxopt/knapsack.py), el presupuesto por niveles, el modelo que responde y el
verificador del cálculo. Un solo Qwen3-1.7B base responde en los dos dominios.

Fecha de consulta. `hoy` se pasa al dominio elegido. Sin `hoy`, cada parte del rancho usa el último día con datos de
su propio registro, así que «ayer» se entiende en las dos.

Devuelve un dict con las mismas llaves en los dos dominios:
  dominio          invernadero | campo | None
  ruta             {"por", "aclaracion", "ms"} del enrutador
  respuesta_final  la respuesta después del verificador, o None si el sistema se abstiene
  abstencion       razón en español si no hay respuesta, o None
  lectura          {"estado", "marco"}: consenso de los analizadores y el marco que se usó
  contexto         {"tokens", "B"}: lo que eligió la DP
  calculo          sin_calculo | igual | corregida (verificador contra la herramienta)
  campo            estado de la verificación de campo (solo en el campo abierto), o None
  revisor          {"margen", "umbral", "acepta", "dato"} de rancho/revisor.py, o None si no se usó
  detalle          la salida completa del motor del dominio
"""
import os

from . import revisor as rev
from . import ruta

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_INVERNADERO = os.environ.get("AGC_DIR", os.path.join(RAIZ, "data", "agc2019"))
LORA = os.path.join(RAIZ, "results", "parser_lora")
_S = {}


class Invernadero:
    """El sistema v11 del invernadero en una sola llamada. Carga el analizador Qwen3 la primera vez que se usa."""

    def __init__(self, modelo, datos=DATOS_INVERNADERO, con_qwen3=True):
        from ctxopt import checks, data, nlparse, tokens, tools
        from ctxopt import tree as ctree
        self.modelo = modelo
        self.tc = tokens.TokenCounter()
        self.tr = ctree.TelemetryTree(data.load(datos, econ=True), self.tc,
                                      cache_dir=os.path.join(RAIZ, "results", "cache"))
        self.S = self.tr.day_str
        self.ex = tools.Executor(self.tr)
        self.reglas = nlparse.RuleParser(self.S)
        self.checker = checks.Checker(self.S)
        self.con_qwen3 = con_qwen3 and os.path.exists(os.path.join(LORA, "adapters.safetensors"))
        self._qwen = None

    def qwen(self):
        if self._qwen is None and self.con_qwen3:
            from ctxopt import llm, llmparse
            self._qwen = llmparse.ConstrainedLLMParser(llm.MLXModel(adapter_path=LORA), self.S, few_shot=False)
        return self._qwen

    def leer(self, texto, hoy=None):
        """(clave del marco o None, estado del consenso, detalle). Política de v11 con lo que hay cargado."""
        from ctxopt import confidence, consensus
        kr = self.reglas.parse_key(texto, hoy)
        P = self.qwen()
        if P is None:
            return kr, consensus.SOLO_REGLAS if kr else consensus.NINGUNO, {"reglas": kr, "qwen3": None}
        kq = P.parse_key(texto, hoy)
        det = {"reglas": kr, "qwen3": kq}

        def decide(a, b):
            k, d = consensus.by_checks(self.checker, texto, hoy, a, b)
            det.update(d, por="comprobaciones")
            if k is None:
                ev = self.checker.evidence(texto, hoy)
                orden = (list(dict.fromkeys(ev["codes"] + ev["named_vars"])), ev["named"])
                try:
                    det["margen"] = confidence.FrameScorer(P).margin(texto, a, b, *orden)
                except (TypeError, KeyError, ValueError):     # un marco incompleto no se puede escribir
                    det["margen"] = None
                det["por"] = "margen"
                k = consensus.by_votes(margin=det["margen"])
            det["gana"] = ("reglas", "qwen3")[k]
            return k
        k, estado = consensus.combine(kr, kq, decide)
        return k, estado, det

    def responder(self, texto, hoy=None, max_tokens=120):
        from ctxopt import llm, pipeline, queries, semantic, verify
        clave, estado, det = self.leer(texto, hoy)
        out = {"marco": clave, "consenso": {"estado": estado, "detalle": det}, "contexto": None,
               "respuesta_llm": None, "respuesta_final": None, "calculo": None, "abstencion": None}
        if clave is None:
            out["abstencion"] = "no entendí la pregunta: %s" % (getattr(self.reglas, "why", None) or "sin marco")
            return out
        op, parts = semantic.parse_frame_key(clave, self.S)
        kind = "comp" if op in ("argmax", "argmin") else "multi" if op == "multi" else \
            "time" if parts[0].kind == "time_max" else "date" if parts[0].kind == "argmax_day" else "num"
        keys = [p.key for p in parts] if op == "multi" else None
        q = queries.Query("rancho", "rancho", texto, parts, "num", None, op=op, family="rancho")
        sel = pipeline.select_stepped(self.tr, q, (self.ex, self.tc), op)
        qf = queries.Query("rancho", "p", texto, [], kind, {k: 0 for k in keys} if keys else None)
        o = self.modelo.complete(llm.build_prompt(sel["text"], qf, today=hoy, tool=True), temperature=0.0, seed=0,
                                 max_tokens=max_tokens)
        pred = llm.parse_answer(o["text"], kind, keys)
        final, calc = verify.apply(pred, sel.get("tool_answer"))
        self.modelo.mx.clear_cache()
        out.update(contexto={"texto": sel["text"], "tokens": int(sel["tokens"]), "B": sel.get("B"),
                             "nivel": sel.get("level")},
                   respuesta_llm={"texto": o["text"], "leida": pred}, respuesta_final=final, calculo=calc,
                   tipo_respuesta=kind)
        return out


def calculo_campo(d):
    """
    Estado del verificador del cálculo en el campo, deducido de la salida de granja.consenso.responder, que no lo
    expone (ese módulo quedó congelado para su corrida ciega y no se toca). Sin línea «Cálculo» en el contexto no
    hubo cálculo. Si la hubo, la respuesta final es la de la herramienta: igual si el modelo la reprodujo y
    corregida si no.
    """
    from ctxopt import verify
    if d.get("contexto") is None or d.get("respuesta_llm") is None:
        return None
    if not any(x.startswith("Cálculo") for x in d["contexto"]["texto"].splitlines()):
        return verify.SIN_CALCULO
    return verify.IGUAL if verify.consistent(d["respuesta_llm"]["leida"], d["respuesta_final"]) else verify.CORREGIDA


def enrutador():
    """Solo el enrutador, sin cargar modelos: los dos analizadores por reglas."""
    if "ok" in _S:
        return _S["enrutador"]
    if "enrutador_solo" not in _S:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from ctxopt import data, tokens
        from ctxopt import tree as ctree
        from granja import seleccion
        tr = ctree.TelemetryTree(data.load(DATOS_INVERNADERO, econ=True), tokens.TokenCounter(),
                                 cache_dir=os.path.join(RAIZ, "results", "cache"))
        _S["enrutador_solo"] = ruta.Enrutador.abrir(tr.day_str, seleccion.abrir())
    return _S["enrutador_solo"]


def sistema(con_qwen3=True):
    """Arma una sola vez los dos motores y el enrutador. Un solo Qwen3-1.7B base responde en los dos dominios."""
    if "ok" not in _S:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from ctxopt import llm
        from granja import consenso as gcons
        modelo = gcons._SISTEMA.get("_responde") or llm.MLXModel()
        gcons._SISTEMA["_responde"] = modelo
        motor_campo, analizador_campo = gcons._sistema()[:2]
        inv = Invernadero(modelo, con_qwen3=con_qwen3)
        _S.update(ok=True, modelo=modelo, invernadero=inv, campo=gcons,
                  enrutador=ruta.Enrutador(inv.reglas, analizador_campo), motor_campo=motor_campo,
                  revisor=_revisor(gcons))
    return _S


def _revisor(gcons):
    """El revisor usa el Qwen3-4B local. Si el campo ya lo cargó como segundo analizador, es el mismo objeto. Si la
    carpeta del modelo no está, no hay revisor y la salida lo dice. RANCHO_SIN_REVISOR=1 lo apaga."""
    if os.environ.get("RANCHO_SIN_REVISOR"):
        return None
    P = gcons._sistema()[2]
    grande = getattr(P, "M", None)                       # el envoltorio (LocalModel) que usa el analizador del campo
    if grande is None or getattr(grande, "repo", "") != gcons.RUTA_4B:
        if not os.path.isdir(gcons.RUTA_4B) and not gcons.RUTA_4B.startswith("mlx-community/"):
            return None
        from ctxopt.confidence import LocalModel
        grande = LocalModel(gcons.RUTA_4B)
    return rev.Revisor(grande)


def responder(texto, hoy=None, dominio=None):
    """Responde una pregunta sobre cualquier parte del rancho. dominio fuerza la parte (invernadero o campo) cuando
    el usuario ya aclaró una pregunta ambigua."""
    S = sistema()
    r = S["enrutador"].decidir(texto, hoy, hoy, por_omision=True)
    dom = dominio or r["dominio"]
    hoy = r["hoy"].get(dom)
    out = {"dominio": dom, "ruta": {"por": "usuario" if dominio else r["por"], "aclaracion": r["aclaracion"],
                                    "ms": r["ms"]},
           "respuesta_final": None, "abstencion": None, "lectura": None, "contexto": None, "calculo": None,
           "campo": None, "revisor": None, "detalle": None}
    if dom is None:
        out["abstencion"] = r["aclaracion"]
        return out
    try:
        d = S["campo"].responder(texto, hoy) if dom == ruta.CAMPO else S["invernadero"].responder(texto, hoy)
    except Exception as e:                               # noqa: BLE001  una pregunta rara no debe tirar el programa
        out["abstencion"] = "no pude leer la pregunta en %s (%s)" % (dom, type(e).__name__)
        return out
    if dom == ruta.CAMPO:
        v = d.get("verificacion") or {}
        out.update(respuesta_final=d["respuesta_final"], abstencion=d["abstencion"],
                   lectura={"estado": d["consenso"]["estado"], "marco": (d["marco"] or {}).get("clave")},
                   contexto=None if d["contexto"] is None else {"tokens": d["contexto"]["tokens"],
                                                                "B": d["contexto"]["B"]},
                   calculo=calculo_campo(d), campo=v.get("estado"), detalle=d)
    else:
        out.update(respuesta_final=d["respuesta_final"], abstencion=d["abstencion"],
                   lectura={"estado": d["consenso"]["estado"], "marco": d["marco"]},
                   contexto=None if d["contexto"] is None else {"tokens": d["contexto"]["tokens"],
                                                                "B": d["contexto"]["B"]},
                   calculo=d["calculo"], detalle=d)
    # segunda lectura del resultado: si el dato no responde la pregunta, el programa se abstiene
    if out["respuesta_final"] is not None and S.get("revisor") is not None:
        dato = rev.dato_campo(d["contexto"]["texto"]) if dom == ruta.CAMPO else rev.dato_invernadero(d["marco"], S["invernadero"].S)
        if dato is not None:
            out["revisor"] = S["revisor"].revisar(texto, dato, hoy)
            if not out["revisor"]["acepta"]:
                out["respuesta_final"] = None
                out["abstencion"] = "no estoy seguro de que el dato que entendí responda tu pregunta (%s)" % dato
    return out
