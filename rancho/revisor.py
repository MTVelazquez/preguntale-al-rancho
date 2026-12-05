# -*- coding: utf-8 -*-
"""
Revisor: ¿el dato que el programa va a entregar responde la pregunta?

Por qué. Con preguntas de otra mano (docs/rancho.md, sección 4.3) el programa contestó cosas que no se le
preguntaron: una pregunta ajena al rancho que un analizador por reglas leyó como si fuera suya, una pregunta mixta
contestada a medias, o una pregunta válida leída con la variable equivocada. Los analizadores no pueden ver ese
error porque es suyo. Hace falta una segunda lectura independiente del resultado, no de la pregunta.

Qué hace. Un modelo local más grande (Qwen3-4B, sin ajuste) recibe la pregunta, la fecha de consulta y la
descripción en español del dato que se va a entregar (la línea de cálculo, sin el valor). Elige entre «sí responde»
y «no, pide otra cosa». Se leen las log-probabilidades de las dos opciones en los dos órdenes, para quitar el sesgo
de posición, y se restan: margen = log P(sí) - log P(no). Si el margen queda debajo del umbral el programa se
abstiene y muestra el dato que había entendido. No genera texto y no cambia ninguna respuesta: solo puede callar.

Umbral. TAU = -10, fijado con la regla escrita antes de medir: el mayor umbral menor o igual a 0 que rechaza a lo
más 3 % de preguntas válidas de diseño (150 del invernadero y 99 del campo). Con ese umbral, en diseño dejó pasar
0 de 13 preguntas ajenas y 0 de 60 datos cruzados del invernadero. La medición retenida está en
experiments/rancho_controles.py (segundo juego de controles).

Es la misma idea que el verificador del cálculo (CRITIC): la corrección útil viene de comparar contra algo externo,
no de pedirle al modelo que dude de sí mismo. Y es abstención, no corrección (TrustSQL).
"""
TAU = -10.0
SISTEMA = ("Eres un revisor estricto. Recibes la pregunta de un usuario y la descripción del dato que un programa va "
           "a entregar como respuesta. Decide si ese dato responde exactamente lo que se pregunta. Si la pregunta "
           "pide otra cosa, pide algo más, o habla de algo que el dato no cubre, la respuesta es no. Las fechas "
           "relativas de la pregunta (ayer, la semana pasada, este mes) se cuentan desde la fecha de consulta. Si la "
           "pregunta no dice de qué compartimento o lote, se entiende que pide todos.")
SI, NO = "Sí, el dato responde la pregunta.", "No, la pregunta pide otra cosa."


def prompt(texto, dato, no_primero=False, hoy=None):
    a, b = (NO, SI) if no_primero else (SI, NO)
    user = "%sPregunta: %s\nDato que se va a entregar: %s\nA) %s\nB) %s\n¿Cuál es correcta?" % (
        "Fecha de consulta: %s\n" % hoy if hoy else "", texto, dato, a, b)
    return "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % (SISTEMA, user)


class Revisor:
    """modelo: un objeto con .model y .tok de mlx-lm (ctxopt.confidence.LocalModel)."""

    def __init__(self, modelo, tau=TAU):
        import mlx.core as mx
        self.mx, self.M, self.tau, self.calls = mx, modelo, tau, 0
        ids = [modelo.tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
        assert all(len(i) == 1 for i in ids), ids
        self.tA, self.tB = ids[0][0], ids[1][0]

    def _ab(self, p):
        mx = self.mx
        ids = self.M.tok.encode(p, add_special_tokens=False)
        out = self.M.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = out - mx.logsumexp(out)
        r = float(lp[self.tA]), float(lp[self.tB])
        self.calls += 1
        mx.clear_cache()
        return r

    def margen(self, texto, dato, hoy=None):
        """log P(sí) - log P(no), sumando los dos órdenes de las opciones."""
        a1, b1 = self._ab(prompt(texto, dato, False, hoy))       # A = sí
        a2, b2 = self._ab(prompt(texto, dato, True, hoy))        # A = no
        return (a1 + b2) - (b1 + a2)

    def revisar(self, texto, dato, hoy=None):
        m = self.margen(texto, dato, hoy)
        return {"margen": m, "umbral": self.tau, "acepta": m >= self.tau, "dato": dato}


def dato_invernadero(clave, dias):
    """Descripción del marco del invernadero con el vocabulario de las líneas de cálculo, o None si no se puede."""
    from ctxopt import consensus, semantic
    try:
        op, parts = semantic.parse_frame_key(clave, dias)
        return consensus.describe(op, parts, dias)
    except (TypeError, KeyError, ValueError, IndexError):
        return None


def dato_campo(contexto):
    """La línea de cálculo del contexto del campo, sin el valor."""
    ls = [x for x in (contexto or "").splitlines() if x.startswith("Cálculo")]
    return ls[-1].split(" = ")[0] if ls else None
