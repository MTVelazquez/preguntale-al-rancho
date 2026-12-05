"""Palabras que el rancho no conoce: sirve para no ofrecer una encuesta de un dato del maíz cuando la pregunta habla de
otra cosa («¿Con qué fumigo la plaga de mi repollo?»).

Una palabra es conocida si la usan los analizadores, el catálogo, el enrutador o las plantillas de preguntas del
rancho (sus cadenas en el código), si sale en las paráfrasis de diseño (si están en data/granja/parafrasis), si es una
palabra común del español de la lista de abajo o si es el nombre de un compartimento. Antes de comparar, el texto pasa por la misma limpieza que usa
el analizador del campo (normalización, abreviaturas y errores de dedo). Además cuenta como conocida una palabra de 5
letras o más que comparte las primeras 5 con una conocida o que está a un error de dedo de una conocida.

Si marca una pregunta válida, no se pierde una respuesta: la demo dice qué palabra no reconoce y qué datos tiene.
"""
import functools
import glob
import json
import os
import re
import tokenize
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUENTES = ["granja/analizador.py", "granja/analizador_llm.py", "granja/catalogo.py", "granja/marco.py",
           "granja/preguntas.py", "granja/preguntas_clima.py", "granja/preguntas_granja.py", "granja/consenso.py",
           "ctxopt/nlparse.py", "ctxopt/data.py", "ctxopt/queries.py", "ctxopt/semantic.py", "rancho/ruta.py"]
DISENO = ["diseno.jsonl", "diseno_b.jsonl", "diseno_c.jsonl", "granja_diseno.jsonl", "clima_diseno.jsonl"]
COMUNES = """a al algo alguna algun alguno algunos algunas ante antes aqui asi aun aunque bajo bien cada casi como con
contra cual cuales cuando cuanto cuanta cuantos cuantas de del desde donde dos durante el ella ellas ellos en entre
era eran es esa ese eso esta este esto estos estas fue fueron ha han hay hasta hoy ayer manana la las le les lo los mas
me mi mis muy nada ni no nos nuestro nuestra o otra otro otros para pero poco por porque pues que quien se segun ser
si sin sobre solo su sus tal tambien tan tanto te ti tu tus un una uno unos unas usted ustedes y ya yo
esta estan estaba estaban estuvo estuvieron estado estar haber habia hubo hace hacer hizo tener tiene tienen tenia tuvo
tuvieron ir va van iba dar dio dieron dime dame decir dice saber sabes quiero quieres querer puedo puede pueden
poder ver veo mira oye porfa favor gracias hola buenas buenos dias tardes noches entonces luego despues ahora todavia
siempre nunca todo toda todos todas mismo misma cosa cosas forma manera vez veces parte partes tipo tipos numero
bastante mucho mucha muchos muchas menos mejor peor mayor menor alto alta nuevo nueva primer primero primera ultimo
ultima ultimos salio salieron sale anda andaba anduvo paso pasado pasada pasa queda quedo tengo tenemos hemos
hiciste hicimos""".split()


def _palabras(t):
    return re.findall(r"[a-z]+", unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode())


@functools.lru_cache(maxsize=1)
def vocabulario():
    V = set(COMUNES)
    for f in FUENTES:
        if not os.path.exists(os.path.join(ROOT, f)):
            continue
        with open(os.path.join(ROOT, f), encoding="utf-8") as h:
            for tok in tokenize.generate_tokens(h.readline):
                if tok.type == tokenize.STRING:
                    V.update(_palabras(tok.string))
    for f in DISENO:
        p = os.path.join(ROOT, "data", "granja", "parafrasis", f)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as h:
                for x in h:
                    if x.strip():
                        V.update(_palabras(json.loads(x)["texto"]))
    from ctxopt.data import COMPARTMENTS
    for c in COMPARTMENTS:
        V.update(_palabras(c))
    largas = [v for v in V if len(v) >= 5]
    return frozenset(V), frozenset(v[:5] for v in largas), tuple(largas)


def desconocidas(texto):
    """Las palabras de 4 letras o más del texto que el rancho no conoce, en orden y sin repetir."""
    from ctxopt.nlparse import normalize, osa
    from granja.analizador import conocida, corrige, expande
    V, pref, largas = vocabulario()
    out = []
    for w in re.findall(r"[a-z]+", corrige(expande(normalize(texto)))):
        if len(w) < 4 or w in V or conocida(w) or w in out:
            continue
        if len(w) >= 5 and (w[:5] in pref or any(abs(len(v) - len(w)) <= 1 and osa(w, v) <= 1 for v in largas)):
            continue
        out.append(w)
    return out
