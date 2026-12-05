# -*- coding: utf-8 -*-
"""
Confianza de Qwen3 en un marco (v11), por decodificación forzada.

El analizador Qwen3 (llmparse) escribe el marco como un JSON corto. Aquí se toma el marco de OTRO analizador (el
de reglas), se escribe en ese mismo JSON y se le pregunta al mismo modelo, con el mismo prompt, qué probabilidad
le da:

    log P(json | prompt) = suma de log P(token_j | prompt, tokens anteriores)

El margen es log P(json de Qwen3) - log P(json de reglas). Un margen grande dice que Qwen3 descarta con fuerza
la lectura de las reglas. No se entrena nada y no se genera texto: es una pasada del modelo por marco.

frame_json escribe un marco (cadena canónica) como lo escribiría llmparse. Los tipos que solo tienen las reglas
(último valor, máximo o mínimo de un periodo) no existen en el esquema de Qwen3 y devuelven None: ahí la señal
no está disponible.
"""
from .data import COMPARTMENTS, VAR
from .llmparse import CODE_ES, ConstrainedLLMParser, fix_typos
from .semantic import parse_frame_key

OP_ES = {"value": "valor", "ratio": "cociente", "argmax": "mayor", "argmin": "menor", "multi": "varios"}
KIND_TIPO = {"period_sum": "total_del_periodo", "week_sum": "total_del_periodo", "day_mean": "promedio_diario",
             "week_mean": "promedio_diario", "period_mean": "promedio_diario", "day_max": "maximo_del_dia",
             "day_min": "minimo_del_dia", "time_max": "hora_del_maximo", "argmax_day": "dia_con_el_maximo",
             "hours_outside": "horas_fuera_del_rango", "hours_above": "horas_por_encima_del_umbral",
             "hours_below": "horas_por_debajo_del_umbral"}


def frame_json(key, day_str, var_order=(), comp_order=()):
    """
    JSON de llmparse para un marco, o None si el esquema de Qwen3 no lo puede escribir.
    var_order y comp_order: orden de aparición en el texto (llmparse lista las variables y los dos compartimentos
    de una comparación en ese orden); lo que no esté ahí va al final, en el orden del marco.
    """
    op, parts = parse_frame_key(key, day_str)
    if any(p.kind not in KIND_TIPO or p.var not in CODE_ES for p in parts):
        return None

    def ordered(items, order):
        return sorted(items, key=lambda x: (order.index(x) if x in order else len(order), items.index(x)))

    p = parts[0]
    comps = list(dict.fromkeys(q.comp for q in parts))
    vs = list(dict.fromkeys(q.var for q in parts))
    thr = "null"
    if op == "ratio":
        vs, tipo = [p.var, parts[1].var], "total_del_periodo"
    elif op == "multi" and len(comps) == 1:
        vs = ordered(vs, list(var_order))
        five = [q for q in parts if VAR[q.var].freq == "5min"]
        tipo = KIND_TIPO[(five[0] if five else p).kind]
    else:
        tipo = KIND_TIPO[p.kind]
        if p.kind == "hours_outside":
            thr = "[%g, %g]" % (p.thr, p.thr2)
        elif p.kind in ("hours_above", "hours_below"):
            thr = "[%g]" % p.thr
    if op in ("argmax", "argmin", "multi") and len(comps) > 1:
        cs = '"todos"' if set(comps) == set(COMPARTMENTS) else ", ".join(
            '"%s"' % c for c in ordered(comps, list(comp_order)))
    else:
        cs = '"%s"' % comps[0]
    return '{"op": "%s", "vars": [%s], "comps": [%s], "tipo": "%s", "umbral": %s}' % (
        OP_ES[op], ", ".join('"%s"' % CODE_ES[v] for v in vs), cs, tipo, thr)


class FrameScorer:
    """log P que el analizador Qwen3 (llmparse.ConstrainedLLMParser con su LoRA) le da a un marco escrito."""

    def __init__(self, parser):
        self.P, self.mx, self.calls = parser, parser.mx, 0

    def logp(self, text, js):
        mx, P = self.mx, self.P
        ids = P._encode(P.prompt(fix_typos(text)))
        gen = P._encode(js)
        out = P.model(mx.array(ids + gen)[None])[0].astype(mx.float32)       # en bf16 el log-softmax pierde unidades
        lp = out[len(ids) - 1:-1]
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        s = float(mx.sum(mx.take_along_axis(lp, mx.array(gen)[:, None], axis=-1)))
        self.calls += 1
        mx.clear_cache()
        return s

    def margin(self, text, key_rules, key_qwen, var_order=(), comp_order=()):
        """log P(marco de Qwen3) - log P(marco de reglas), o None si alguno no se puede escribir."""
        S = self.P.S
        jr, jq = (frame_json(k, S, var_order, comp_order) for k in (key_rules, key_qwen))
        if jr is None or jq is None:
            return None
        return self.logp(text, jq) - self.logp(text, jr)


# ----------------------------------------------------------------------
# tercer lector: un modelo local más grande, sin ajuste
# ----------------------------------------------------------------------
class LocalModel:
    """Modelo MLX desde una carpeta local (llm.MLXModel baja el repositorio; aquí no se baja nada)."""

    def __init__(self, path):
        import mlx.core as mx
        from mlx_lm import load
        self.mx, self.repo = mx, path
        self.model, self.tok = load(path)


class PlainReader(ConstrainedLLMParser):
    """El prompt de llmparse con sus ejemplos y sin el bloque de razonamiento vacío, para un modelo Instruct sin
    LoRA. Con FrameScorer da el margen del tercer lector entre dos marcos."""

    def prompt(self, text):
        return super().prompt(text).replace("<think>\n\n</think>\n\n", "")
