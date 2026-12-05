# -*- coding: utf-8 -*-
"""
respuesta.py  Del texto del modelo de lenguaje a la respuesta final del dominio granja.

Qué se reusa del dominio original sin cambios (ctxopt no se toca):
  el prompt       ctxopt.llm.build_prompt, con el mismo mensaje de sistema y la misma plantilla. Con herramienta
                  se usa tool=True, igual que allá.
  número y fecha  ctxopt.llm.parse_answer con sus tipos "num" y "date".
  verificador     ctxopt.verify.apply, dentro de granja.verificacion.aplicar.

Qué cambia, y por qué: el dominio original responde números, horas, fechas y nombres de compartimento. La granja
responde además un lote, una categoría de la encuesta y un estado de verificación, y parse_answer no los conoce
(su tipo "comp" busca los compartimentos del invernadero). Aquí se leen así, con reglas fijadas antes de correr
el modelo:
  lote       el único nombre de lote de la granja que aparece en la respuesta, como palabra completa. Si aparecen
             dos o ninguno, no hay respuesta.
  categoría  el texto tal cual, sin espacios a los lados. Se califica exacto, sin distinguir mayúsculas.
  estado     el código del estado (confirmado, contradicho, no_verificable_por_satelite, sin_campo) o su etiqueta
             («confirmado por el campo», «contradicho por el campo», «no verificable por satélite», «sin
             verificación de campo»), sin distinguir mayúsculas, acentos, guiones bajos ni el punto final.
             Cualquier otra cosa no es respuesta.

`final` pega el estado de campo a la respuesta: es granja.verificacion.aplicar con las verificaciones de cada
parte de la pregunta. `eslabon` da el eslabón más débil de la cadena según el grafo.
"""
import json
import re
import unicodedata

from ctxopt import llm

from . import verificacion

TIPO_LLM = {"num": "num", "fecha": "date"}


def prompt(contexto, q, herramienta=False):
    """El prompt del dominio original, sin cambios."""
    return llm.build_prompt(contexto, q, tool=herramienta)


def _crudo(texto):
    """Lo que trae la llave "respuesta" del objeto JSON, o el texto entero si no hay objeto (como parse_answer)."""
    obj = None
    m = re.search(r"\{.*\}", texto, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    return obj.get("respuesta") if isinstance(obj, dict) else texto


def _plano(s):
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip().rstrip(".").strip()


FORMAS_ESTADO = {}
for _e in verificacion.ESTADOS:
    FORMAS_ESTADO[_plano(_e)] = _e
    FORMAS_ESTADO[_plano(verificacion.ETIQUETA[_e])] = _e


def leer_lote(s, lotes):
    """El único lote que aparece en el texto como palabra completa, o None."""
    s = str(s).upper()
    hits = [x for x in lotes if re.search(r"(?<![A-Z0-9-])%s(?![A-Z0-9-])" % re.escape(str(x).upper()), s)]
    return hits[0] if len(hits) == 1 else None


def leer(texto, q, lotes=()):
    """Respuesta del modelo según el tipo de la pregunta. None si no se puede leer.
    lotes: nombres de los lotes de la granja (para las preguntas cuya respuesta es un lote)."""
    if q.kind in TIPO_LLM:
        return llm.parse_answer(texto, TIPO_LLM[q.kind])
    raw = _crudo(texto)
    if raw is None:
        return None
    if q.kind == "lote":
        return leer_lote(raw, lotes)
    if q.kind == "estado":
        return FORMAS_ESTADO.get(_plano(raw))
    if q.kind == "cat":
        return str(raw).strip() or None
    if q.kind in ("tabla", "rango", "estados", "varias"):
        if not isinstance(raw, dict) or not raw:
            return None
        out = {}
        for k, v in raw.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = float(v)
            elif isinstance(v, str) and re.fullmatch(r"\s*-?\d+(?:[.,]\d+)?\s*", v):
                out[str(k)] = float(v.replace(",", "."))
            elif v is not None:
                out[str(k)] = str(v).strip()
        return out or None
    raise ValueError(q.kind)


def canon(pred):
    """Forma canónica de una respuesta para medir el acuerdo entre ejecuciones (la de ctxopt.llm.canon)."""
    return llm.canon(pred)


def eslabon(vs):
    """Eslabón más débil entre las partes de una respuesta, según el grafo: el de menor cifra. Devuelve
    {"nodo", "nombre", "valor", "medida", "ciega"} o None si ninguna parte tiene una cifra en su cadena."""
    es = [v.evidencia.get("eslabon_debil") for v in vs if v is not None]
    es = [e for e in es if e and e.get("valor") is not None]
    return min(es, key=lambda e: (e["valor"], e["nodo"])) if es else None


def final(pred, sel, vs):
    """Respuesta final con su estado de campo. pred: lo que leyó `leer`. sel: la selección (su "tool_answer" es
    lo que el modelo tuvo a la vista). vs: verificaciones de las partes (Motor.verificaciones(q)).
    Una respuesta de varias llaves (tabla, rango, conteo por estado, varias respuestas) es la de la herramienta tal
    cual: el verificador de ctxopt junta las llaves del modelo con las de la herramienta, y el modelo a veces
    agrega llaves (estados en cero, lotes que no estaban) que la herramienta no dio."""
    exp = sel.get("tool_answer")
    out = verificacion.aplicar(pred, exp, [v for v in vs if v is not None] or None)
    if isinstance(exp, dict) and exp:
        if "lote" in exp and isinstance(pred, str) and pred.strip().lower() == str(exp["lote"]).lower():
            out["estado_calculo"] = "igual"       # el modelo nombró el lote: el valor lo trae la herramienta
        out["respuesta"] = dict(exp)
        if not out.get("partes"):
            out["texto"] = "Respuesta: %s." % verificacion._texto(out["respuesta"])
    out["eslabon_debil"] = eslabon(vs)
    return out
