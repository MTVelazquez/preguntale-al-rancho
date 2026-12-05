# -*- coding: utf-8 -*-
"""
Analizador de consenso: reglas y Qwen3 leen la misma pregunta por caminos distintos.

  - Si los dos dan el mismo marco, se usa ese (estado "acuerdo"). En los retenidos ciegos 3 a 6, cuando
    coincidieron, el marco fue correcto en todos los casos.
  - Si solo uno da marco, se usa ese (estado "solo_reglas" o "solo_qwen3").
  - Si ninguno da marco, el sistema se abstiene (estado "ninguno").
  - Si dan marcos distintos (estado "desacuerdo") hay que elegir. Hasta v10 ganaba siempre el de reglas. Desde
    v11 se resuelve con señales que el sistema ya tiene, sin entrenar nada, en este orden:

      1. Comprobaciones (ctxopt/checks.py, sin modelo). Un marco que no respeta el esquema o que contradice algo
         que la pregunta dice de forma explícita pierde. Si exactamente uno de los dos pasa, gana ese.
      2. Votos (by_votes), solo si las comprobaciones no deciden. Tres lecturas independientes votan y Qwen3
         necesita dos de tres para ganarle a las reglas:
           a. confianza de Qwen3 (ctxopt/confidence.py): el margen log P(su marco) - log P(marco de reglas) del
              mismo modelo de 1.7B con su LoRA es de al menos TAU;
           b. juez: un modelo local más grande (Qwen3-4B, sin ajuste) lee la pregunta y la descripción en español
              de cada marco y elige, en los dos órdenes (A/B y B/A) para quitar el sesgo de posición;
           c. lector: ese mismo modelo le da más probabilidad al marco de Qwen3 que al de reglas, por
              decodificación forzada con el prompt de ejemplos de llmparse.
         Un voto que no se puede calcular cuenta para las reglas. Sin modelo más grande decide solo el margen.

El estado viaja con la respuesta: una aplicación puede contestar solo con "acuerdo" y pedir una aclaración en los
demás casos, que es la política sin respuestas equivocadas que se reporta aparte (cobertura y precisión).
Cómo se midió cada señal y qué se descartó: docs/criterio_preguntas.md, sección 15.
"""
import os

from .data import VAR
from .tools import part_phrase

ACUERDO, SOLO_REGLAS, SOLO_QWEN, DESACUERDO, NINGUNO = "acuerdo", "solo_reglas", "solo_qwen3", "desacuerdo", "ninguno"

JUDGE_SYSTEM = ("Eres un verificador de preguntas sobre un invernadero. Te doy una pregunta y dos interpretaciones. "
                "Elige la interpretación que pide exactamente lo mismo que la pregunta: la misma variable, el mismo "
                "compartimento, las mismas fechas y el mismo tipo de dato. Responde solo con la letra A o B.")


def _win(p, S):
    a, b = S[p.d0], S[p.d1]
    return "el día %s" % a if p.d0 == p.d1 else "del %s al %s" % (a, b)


def describe(op, parts, S):
    """Descripción en español de un marco, con el vocabulario de las líneas de cálculo."""
    p = parts[0]
    if op == "ratio":
        return "cociente: %s por cada unidad de %s, en %s, %s" % (VAR[p.var].desc, VAR[parts[1].var].desc, p.comp,
                                                              _win(p, S))
    if op in ("argmax", "argmin"):
        comps = [q.comp for q in parts]
        who = "de los seis compartimentos" if len(comps) >= 6 else "entre " + " y ".join(comps)
        return "qué compartimento, %s, tuvo el %s %s de %s %s" % (
            who, "mayor" if op == "argmax" else "menor", part_phrase(p), VAR[p.var].desc, _win(p, S))
    if op == "multi":
        if len({q.var for q in parts}) == 1 and len(parts) > 1:
            return "varios datos: %s de %s en cada uno de estos compartimentos (%s), %s" % (
                part_phrase(p), VAR[p.var].desc, ", ".join(q.comp for q in parts), _win(p, S))
        return "varios datos de %s, %s: %s" % (p.comp, _win(p, S), "; ".join(
            "%s de %s" % (part_phrase(q), VAR[q.var].desc) for q in parts))
    return "un dato: %s de %s en %s, %s" % (part_phrase(p), VAR[p.var].desc, p.comp, _win(p, S))


def judge_prompt(text, today, a, b, think=True):
    """think=True cierra el bloque de razonamiento vacío de los Qwen3 híbridos; el 4B Instruct no lo usa."""
    user = "%sPregunta: %s\nA) %s\nB) %s\n¿Cuál interpretación corresponde a la pregunta?" % (
        "Fecha de hoy: %s\n" % today if today else "", text, a, b)
    return ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s"
            % (JUDGE_SYSTEM, user, "<think>\n\n</think>\n\n" if think else ""))


class Judge:
    """Elige entre dos marcos con un modelo sin adaptador (un objeto con .model y .tok de mlx-lm)."""

    def __init__(self, model, day_str, think=True):
        import mlx.core as mx
        self.mx, self.M, self.S, self.think = mx, model, day_str, think
        ids = [model.tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
        assert all(len(i) == 1 for i in ids), ids
        self.tA, self.tB = ids[0][0], ids[1][0]
        self.calls = 0

    def _ab(self, prompt):
        mx = self.mx
        ids = self.M.tok.encode(prompt, add_special_tokens=False)
        out = self.M.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = out - mx.logsumexp(out)
        self.calls += 1
        r = float(lp[self.tA]), float(lp[self.tB])
        mx.clear_cache()
        return r

    def score(self, text, today, frames):
        """Puntuación de cada uno de los dos marcos (op, partes): suma de log P en los dos órdenes."""
        d = [describe(op, parts, self.S) for op, parts in frames]
        a1, b1 = self._ab(judge_prompt(text, today, d[0], d[1], self.think))
        a2, b2 = self._ab(judge_prompt(text, today, d[1], d[0], self.think))
        return a1 + b2, b1 + a2

    def pick(self, text, today, frames):
        s = self.score(text, today, frames)
        return (0 if s[0] >= s[1] else 1), s


# ----------------------------------------------------------------------
# v11: resolver un desacuerdo
# ----------------------------------------------------------------------
TAU = 12.0            # margen mínimo (nats) para que la confianza de Qwen3 vote por su marco; ver sección 15
BIG_MODEL = os.environ.get("CTX_BIG_MODEL", os.path.expanduser(
    "~/.lmstudio/models/mlx-community/Qwen3-4B-Instruct-2507-4bit"))


def by_checks(checker, text, today, key_rules, key_qwen):
    """
    Paso 1. Devuelve (k, detalle): k = 0 (reglas) o 1 (Qwen3) si exactamente un marco pasa las comprobaciones de
    checks.Checker, o None si pasan los dos o ninguno. detalle lista las reglas que cada marco no pasa.
    """
    ev = checker.evidence(text, today)
    rr = [x for x, _ in checker.reasons(key_rules, ev)]
    rq = [x for x, _ in checker.reasons(key_qwen, ev)]
    k = 1 if rr and not rq else 0 if rq and not rr else None
    return k, {"contra_reglas": rr, "contra_qwen3": rq}


def by_votes(margin=None, judge=None, reader=None, tau=TAU):
    """
    Paso 2. Devuelve 0 (reglas) o 1 (Qwen3). margin: confidence.FrameScorer.margin con el LoRA de 1.7B; judge y
    reader: lo mismo visto por el modelo más grande (positivo = prefiere el marco de Qwen3). Qwen3 gana con dos
    votos de tres; None es un voto que no se pudo calcular y cuenta para las reglas. Sin modelo más grande (judge
    y reader en None) decide solo el margen.
    """
    v = [margin is not None and margin >= tau, judge is not None and judge > 0, reader is not None and reader > 0]
    if judge is None and reader is None:
        return int(v[0])
    return int(sum(v) >= 2)


def model_votes(cases, day_str, adapter, big_model=BIG_MODEL, log=None):
    """
    Calcula las señales con modelo para una lista de desacuerdos. Cada caso es un dict con text, today, reglas y
    qwen3 (marcos como cadena); se le agregan margen, juez y lector (None si no se pudo). Carga un modelo a la
    vez: primero el de 1.7B con su LoRA y, ya liberado, el modelo más grande si existe en disco.
    """
    import gc

    from . import checks, confidence, llm, llmparse
    if not cases:
        return cases
    C = checks.Checker(day_str)
    for c in cases:
        ev = C.evidence(c["text"], c["today"])
        c["_order"] = (list(dict.fromkeys(ev["codes"] + ev["named_vars"])), ev["named"])
        c.update(margen=None, juez=None, lector=None)
    M = llm.MLXModel(adapter_path=adapter)
    F = confidence.FrameScorer(llmparse.ConstrainedLLMParser(M, day_str, few_shot=False))
    for c in cases:
        c["margen"] = F.margin(c["text"], c["reglas"], c["qwen3"], *c["_order"])
    mx = M.mx
    del F, M
    gc.collect()
    mx.clear_cache()
    if big_model and os.path.isdir(big_model):
        B = confidence.LocalModel(big_model)
        J = Judge(B, day_str, think=False)
        R = confidence.FrameScorer(confidence.PlainReader(B, day_str, few_shot=True))
        from .semantic import parse_frame_key
        for c in cases:
            try:
                s = J.score(c["text"], c["today"], [parse_frame_key(c[k], day_str) for k in ("reglas", "qwen3")])
                c["juez"] = s[1] - s[0]
            except (KeyError, TypeError, ValueError):
                c["juez"] = None                   # marco que no se puede describir
            c["lector"] = R.margin(c["text"], c["reglas"], c["qwen3"], *c["_order"])
        del J, R, B
        gc.collect()
        mx.clear_cache()
    elif log:
        log("sin modelo más grande en %s: decide solo el margen" % big_model)
    for c in cases:
        del c["_order"]
    return cases


def combine(key_rules, key_qwen, decide=None):
    """
    (marco de consenso, estado). decide(key_rules, key_qwen) -> 0 o 1 resuelve un desacuerdo; sin decide gana el
    de reglas (v10). En v11 decide sale de by_checks y, si no decide, de by_votes.
    """
    if key_rules and key_rules == key_qwen:
        return key_rules, ACUERDO
    if key_rules and not key_qwen:
        return key_rules, SOLO_REGLAS
    if key_qwen and not key_rules:
        return key_qwen, SOLO_QWEN
    if not key_rules and not key_qwen:
        return None, NINGUNO
    k = decide(key_rules, key_qwen) if decide else 0
    return (key_rules, key_qwen)[k], DESACUERDO
