# -*- coding: utf-8 -*-
"""
Qwen3-1.7B como analizador con decodificacion restringida.

El modelo no escribe JSON libre: el programa escribe el esqueleto
  {"op": ..., "vars": [...], "comps": [...], "tipo": ..., "umbral": ...}
y en cada campo elige, por log-probabilidad del modelo, uno de los valores permitidos por el
esquema dado lo que ya se eligio (una variable exterior solo admite el compartimento Exterior,
un cociente solo admite cosecha entre consumo, etc.). Las fechas se normalizan con las reglas
de nlparse.find_window (la ventana no la decide el LLM) y los umbrales se eligen entre los
numeros que aparecen en el texto; por eso, sin numeros en el texto, ningun tipo de horas (fuera
de rango, por encima o por debajo de un umbral) es valido. Varios datos de una sola variable son, por esquema, los seis
compartimentos. Si el texto pregunta la hora ("a que hora", "a que h", "en que momento") de un valor de un dia, el
unico tipo valido es la hora del maximo (v9: el modelo leia "a que h fue el max." como el maximo). Antes del modelo,
los errores de dedo se corrigen con el vocabulario de las reglas (fix_typos); es lo unico de las reglas que entra al
texto que ve el LLM.

Puntuacion de un candidato c (tokens c_1..c_k) tras el prefijo p:
  log P(c | p) = sum_j log P(c_j | p, c_<j)
calculada con la cache KV del prefijo, que se recorta despues de cada candidato.
"""
import re

import numpy as np

from .data import COMPARTMENTS, EXTERIOR, EXTERIOR_VARS, VAR
from .economics import BANDS
from .nlparse import COMMON, MONTHS, RE_RATIO, TEAM_ALIASES, VOCAB, Calendar, _closest, base_vars, correct_typos, \
    find_comps, find_window, normalize, strip_accents
from .queries import Part
from .semantic import frame_key, normalize_frame

VARS_ES = {
    "costo_calefaccion": "CostHeat", "costo_electricidad": "CostElec", "costo_co2": "CostCO2",
    "costo_mano_de_obra": "CostLabor", "consumo_calefaccion": "Heat_cons",
    "consumo_electricidad_total": "ElecTot", "consumo_electricidad_pico": "ElecHigh",
    "consumo_electricidad_valle": "ElecLow", "consumo_co2": "CO2_cons", "cosecha_clase_a": "ProdA",
    "cosecha_clase_b": "ProdB", "cosecha_total": "ProdTot", "ingreso": "Income", "ganancia_neta": "Profit",
    "temperatura_aire": "Tair", "humedad_relativa": "Rhair", "concentracion_co2": "CO2air",
    "deficit_humedad": "HumDef", "temperatura_tubo_riel": "PipeLow", "temperatura_tubo_cultivo": "PipeGrow",
    "radiacion_solar_exterior": "Iglob", "temperatura_exterior": "Tout", "humedad_exterior": "Rhout",
    "agua_riego": "Irr", "agua_drenaje": "Drain",
}
CODE_ES = {v: k for k, v in VARS_ES.items()}
OPS_ES = {"valor": "value", "cociente": "ratio", "mayor": "argmax", "menor": "argmin", "varios": "multi"}
TIPOS_5MIN = ["promedio_diario", "maximo_del_dia", "minimo_del_dia", "hora_del_maximo", "dia_con_el_maximo",
              "horas_fuera_del_rango", "horas_por_encima_del_umbral", "horas_por_debajo_del_umbral"]
TIPOS_DIA = ["total_del_periodo", "promedio_diario", "dia_con_el_maximo"]
# preguntar la hora de un dia es pedir la hora del maximo; la misma expresion que usan las reglas (nlparse), aqui como
# restriccion del esquema. Se excluye el minimo, que el esquema no tiene como hora.
ASKS_TIME = re.compile(r"\ba que hora|\bhora (?:del|de|en que|en la que|se)\b|en que momento|\ba que horas\b|"
                       r"\bhora exacta\b|\ba que h\b")
ASKS_MIN = re.compile(r"minim|\bmin\b|mas baj|\bmenor\b")
TIPO_CODE = {"total_del_periodo": "total", "promedio_diario": "promedio", "maximo_del_dia": "maximo",
             "minimo_del_dia": "minimo", "hora_del_maximo": "hora_del_maximo", "dia_con_el_maximo": "dia_del_maximo",
             "horas_fuera_del_rango": "horas_fuera_de_rango", "horas_por_encima_del_umbral": "horas_por_encima",
             "horas_por_debajo_del_umbral": "horas_por_debajo"}
COMPS_ES = COMPARTMENTS + [EXTERIOR, "todos"]
# v10: evidencia del texto que acota el esquema antes de preguntar al modelo (todas son definiciones del esquema)
MONEY_VARS = ["costo_calefaccion", "costo_electricidad", "costo_co2", "costo_mano_de_obra", "ingreso", "ganancia_neta"]
MONEY_CUE = re.compile(r"\beuros?\b|\beur\b")
# sentido de un ranking o de una comparación; "más" a secas no cuenta ("más seco" es el menor de la humedad)
UP_CUE = re.compile(r"\bmayor(?:es)?\b|\bmas alt[oa]s?\b|\bmaxim[oa]s?\b|\bmax\b|\bmas elevad[oa]s?\b")
DOWN_CUE = re.compile(r"\bmenor(?:es)?\b|\bmas baj[oa]s?\b|\bminim[oa]s?\b|\bmin\b|\bmenos\b")


def text_evidence(norm_fixed, norm, original):
    """
    Lo que el texto dice de forma explicita y que el esquema convierte en restriccion:
      ratio   pide algo "por MJ" o "por kWh" (o la eficiencia): la operacion es el cociente;
      named   compartimentos nombrados: con exactamente uno no puede ser un ranking ni una comparacion;
      codes   codigos de variable escritos tal cual (Tout, Rhair, Heat_cons): esas variables van en el marco;
      money   pide euros: la variable de un valor o de un ranking es un costo, el ingreso o la ganancia;
      sense   "up" si el texto solo habla de mayor, más alto o máximo y "down" si solo de menor, más bajo, mínimo o
              menos: un ranking no puede ir en el sentido contrario. None si aparecen los dos o ninguno;
      named_vars  variables de clima y de recursos que el texto nombra, por su codigo o con el vocabulario de las
              reglas (nlparse.base_vars): una lista de varios datos no puede traer una variable que el texto no
              nombra. Solo acota cuando el texto nombra al menos dos.
    """
    t = norm_fixed
    up, down = UP_CUE.search(t) is not None, DOWN_CUE.search(t) is not None
    return {"sense": "up" if up and not down else "down" if down and not up else None,
            "ratio": re.search(RE_RATIO, t) is not None,
            "named": [c for c in find_comps(norm, original) if c != EXTERIOR],
            "codes": [c for c in CODE_ES if re.search(r"(?<![a-z0-9_])%s(?![a-z0-9_])" % re.escape(c.lower()), t)],
            "money": MONEY_CUE.search(t) is not None,
            "named_vars": [c for c in dict.fromkeys(base_vars(t, with_weak=True)) if c in CODE_ES]}

SYSTEM = (
    "Traduce la pregunta sobre el invernadero del reto AGC 2019 a un objeto JSON. Campos:\n"
    "op: valor (un dato), cociente (kg de tomate por MJ o por kWh), mayor o menor (qué compartimento tuvo el "
    "mayor o el menor valor), varios (varios datos en una sola respuesta).\n"
    "vars: variables pedidas. Costos en euros: costo_calefaccion, costo_electricidad, costo_co2, "
    "costo_mano_de_obra. Consumos: consumo_calefaccion (MJ), consumo_electricidad_total (kWh, pico más valle), "
    "consumo_electricidad_pico (kWh de 07:00 a 23:00), consumo_electricidad_valle, consumo_co2 (kg). "
    "Cosecha (kg): cosecha_clase_a (primera, comercial), cosecha_clase_b (segunda, no comercial), cosecha_total "
    "(A más B, o sin clase). Dinero: ingreso (ventas), ganancia_neta (utilidad o beneficio neto). Clima interior: "
    "temperatura_aire, humedad_relativa (HR), concentracion_co2 (ppm), deficit_humedad, temperatura_tubo_riel, "
    "temperatura_tubo_cultivo. Exterior: radiacion_solar_exterior, temperatura_exterior, humedad_exterior. "
    "Agua: agua_riego, agua_drenaje.\n"
    "comps: Reference (o Referencia), AICU, Automatoes, Digilog, IUACAAS, TheAutomators (o Automators), "
    "Exterior (afuera, estación meteorológica), o todos.\n"
    "tipo: total_del_periodo (cuánto costó, cuánto se consumió o cosechó, suma), promedio_diario (promedio o "
    "media), maximo_del_dia, minimo_del_dia, hora_del_maximo, dia_con_el_maximo (qué día de la semana), "
    "horas_fuera_del_rango (por debajo de un valor o por encima de otro), horas_por_encima_del_umbral, "
    "horas_por_debajo_del_umbral.\n"
    "umbral: números del rango o del umbral de horas; null si no aplica."
)
EXAMPLES = [
    ("¿Cuánto se pagó de luz en el invernadero de Digilog la segunda semana de febrero?",
     ["valor", ["costo_electricidad"], ["Digilog"], "total_del_periodo", None]),
    ("¿Cuánto costó el CO2 de AICU en diciembre?", ["valor", ["costo_co2"], ["AICU"], "total_del_periodo", None]),
    ("MJ de calefacción que usó Reference en enero", ["valor", ["consumo_calefaccion"], ["Reference"],
                                                       "total_del_periodo", None]),
    ("kWh en horario pico de AICU del 3 al 9 de febrero", ["valor", ["consumo_electricidad_pico"], ["AICU"],
                                                          "total_del_periodo", None]),
    ("gasto diario promedio en mano de obra de IUACAAS en abril", ["valor", ["costo_mano_de_obra"], ["IUACAAS"],
                                                                   "promedio_diario", None]),
    ("kilos de tomate de segunda que sacó TheAutomators en marzo", ["valor", ["cosecha_clase_b"], ["TheAutomators"],
                                                                    "total_del_periodo", None]),
    ("¿Cuál fue el beneficio neto de Automatoes en todo el reto?", ["valor", ["ganancia_neta"], ["Automatoes"],
                                                                    "total_del_periodo", None]),
    ("kg de tomate por kWh de iluminación en Digilog en febrero", ["cociente", ["cosecha_total",
                                                                               "consumo_electricidad_total"],
                                                                   ["Digilog"], "total_del_periodo", None]),
    ("¿Cuál de los equipos gastó menos en calefacción en febrero?", ["menor", ["costo_calefaccion"], ["todos"],
                                                                      "total_del_periodo", None]),
    ("¿Qué invernadero vendió más tomate en marzo?", ["mayor", ["ingreso"], ["todos"], "total_del_periodo", None]),
    ("horas con la temperatura fuera de 18-25 °C en AICU el 4 de enero", ["valor", ["temperatura_aire"], ["AICU"],
                                                                          "horas_fuera_del_rango", [18, 25]]),
    ("¿Cuántas horas estuvo la HR por debajo de 55 % o por encima de 85 % en Reference el 6 de marzo?",
     ["valor", ["humedad_relativa"], ["Reference"], "horas_fuera_del_rango", [55, 85]]),
    ("¿Cuántas horas tuvo Digilog más de 700 ppm de CO2 el 2 de febrero?", ["valor", ["concentracion_co2"],
                                                                            ["Digilog"], "horas_por_encima_del_umbral",
                                                                            [700]]),
    ("¿A qué hora pegó más fuerte el sol el 9 de enero?", ["valor", ["radiacion_solar_exterior"], ["Exterior"],
                                                          "hora_del_maximo", None]),
    ("En la semana del 6 al 12 de enero, ¿qué día drenó más IUACAAS?", ["valor", ["agua_drenaje"], ["IUACAAS"],
                                                                         "dia_con_el_maximo", None]),
    ("Mínimo de HR de Reference el 7 de febrero", ["valor", ["humedad_relativa"], ["Reference"], "minimo_del_dia",
                                                   None]),
    ("Temperatura media de Automatoes en la semana del 2 de marzo", ["valor", ["temperatura_aire"], ["Automatoes"],
                                                                     "promedio_diario", None]),
    ("¿Quién tuvo más déficit de humedad en promedio el 8 de marzo, AICU o Digilog?",
     ["mayor", ["deficit_humedad"], ["AICU", "Digilog"], "promedio_diario", None]),
    ("Dame la T media, la HR media y el CO2 medio de Automatoes el 2 de abril",
     ["varios", ["temperatura_aire", "humedad_relativa", "concentracion_co2"], ["Automatoes"], "promedio_diario",
      None]),
    ("Resumen de Digilog en la semana del 10 de febrero: temperatura y HR promedio, total de drenaje",
     ["varios", ["temperatura_aire", "humedad_relativa", "agua_drenaje"], ["Digilog"], "promedio_diario", None]),
    ("Máxima de temperatura del tubo de cultivo en cada uno de los seis compartimentos el 1 de marzo",
     ["varios", ["temperatura_tubo_cultivo"], ["todos"], "maximo_del_dia", None]),
]


def ft_prompt(question):
    """Mensaje de usuario del modelo ajustado con LoRA (catalogo y pregunta, sin ejemplos)."""
    return SYSTEM + "\nPregunta: " + question


def _numbers(norm):
    """Numeros del texto que no son parte de una fecha (candidatos a umbral)."""
    t = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{1,2}/\d{4}\b", " ", norm)
    t = re.sub(r"\b\d{1,2}(?:ro|o)?(?: de)? (?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|"
               r"octubre|noviembre|diciembre|ene|feb|mar|abr|may|jun|jul|ago|sep|sept|oct|nov|dic)\b", " ", t)
    t = re.sub(r"\b(?:del?|al|y el|entre el) \d{1,2}\b(?= (?:al|y|a) \d{1,2} (?:de )?(?:enero|febrero|marzo|abril|"
               r"mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre|ene|feb|mar|abr|may|jun|jul|ago|sep|"
               r"oct|nov|dic)\b)", " ", t)
    t = re.sub(r"\bsemana (?:iso )?\d{1,2}\b|\b(?:19|20)\d\d\b|\bhace \d+\b|co2", " ", t)
    out = []
    for m in re.finditer(r"\d+(?:[.,]\d+)?", t):
        x = float(m.group(0).replace(",", "."))
        if x not in out:
            out.append(x)
    return out


def fix_typos(text):
    """Errores de dedo corregidos en el texto original (sin normalizarlo): cada palabra desconocida pasa a la
    unica del vocabulario de nlparse a distancia 1 (2 desde 8 letras), como en las reglas. Respeta acentos,
    mayusculas, numeros y codigos de variable (Tair, CO2air)."""
    def fix(m):
        w = m.group(0)
        k = strip_accents(w.lower())
        if len(k) < 4 or k in VOCAB or k in COMMON or k in TEAM_ALIASES or k in MONTHS or any(c.isupper() for c in w[1:]):
            return w
        c = _closest(k, VOCAB, 1 if len(k) < 8 else 2, same_len=len(k) >= 5)
        if c is None:
            return w
        return c[0].upper() + c[1:] if w[0].isupper() else c
    return re.sub(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?![0-9_])", fix, text)


def trie_best(seqs, rows):
    """
    Índice de la secuencia de tokens de mayor probabilidad (la primera si hay empate), sin evaluarlas todas.

    Las secuencias candidatas se guardan en un trie de tokens. El costo de una arista es -log P(token | prefijo),
    que nunca es negativo, así que el candidato más probable es el camino de menor costo de la raíz a una hoja.
    Lo encuentra una búsqueda de costo uniforme (Dijkstra sobre el trie): la cola de prioridad saca primero el
    nodo de menor costo acumulado y, cuando lo que sale es una hoja, ningún otro camino puede costar menos.
    Cada expansión es una pasada del modelo; las cadenas sin bifurcación se recorren en una sola.

    rows(chain, m0) devuelve una lista r tal que r[m - m0] es el arreglo de log-probabilidades del token que
    sigue al prefijo chain[:m], para m = m0..len(chain). Evaluar todos los candidatos cuesta una pasada por
    candidato; aquí se paga una por cadena expandida.
    """
    import heapq
    seqs = [tuple(x) for x in seqs]
    leaf, children = {}, {}
    for i, sq in enumerate(seqs):
        leaf.setdefault(sq, i)
        for m in range(len(sq)):
            children.setdefault(sq[:m], set()).add(sq[m])
    heap, order = [], 0

    def push(path, cost, lp):
        nonlocal order
        if path in leaf:
            heapq.heappush(heap, (cost, leaf[path], 0, path))
        for t in sorted(children.get(path, ())):
            order += 1
            heapq.heappush(heap, (cost - float(lp[t]), len(seqs) + order, 1, path + (t,)))

    push((), 0.0, rows((), 0)[0])
    while heap:
        cost, _, pending, path = heapq.heappop(heap)
        if not pending:
            return leaf[path]
        chain = path
        while chain not in leaf and len(children[chain]) == 1:
            chain += (next(iter(children[chain])),)
        r = rows(chain, len(path))
        for m in range(len(path), len(chain)):
            cost -= float(r[m - len(path)][chain[m]])
        push(chain, cost, r[len(chain) - len(path)])
    raise ValueError("sin candidatos")


class ConstrainedLLMParser:
    def __init__(self, model, day_str, few_shot=True):
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        import mlx.core as mx
        self.M, self.mx = model, mx
        self.model, self.tok = model.model, model.tok
        self.make_cache, self.trim = make_prompt_cache, trim_prompt_cache
        self.S = day_str
        self.cal = Calendar(day_str)
        head = "<|im_start|>system\n%s<|im_end|>\n" % SYSTEM
        for q, (o, vs, cs, tp, um) in EXAMPLES:
            a = '{"op": "%s", "vars": [%s], "comps": [%s], "tipo": "%s", "umbral": %s}' % (
                o, ", ".join('"%s"' % v for v in vs), ", ".join('"%s"' % c for c in cs), tp,
                "null" if um is None else "[" + ", ".join("%g" % x for x in um) + "]")
            head += ("<|im_start|>user\nPregunta: %s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n%s"
                     "<|im_end|>\n" % (q, a))
        self.head = head
        self.few_shot = few_shot
        self.calls = 0
        self.exhaustive = False
        self.evidence = True          # restricciones por evidencia del texto (v10)

    def prompt(self, text):
        if self.few_shot:
            return self.head + "<|im_start|>user\nPregunta: %s<|im_end|>\n<|im_start|>assistant\n" \
                               "<think>\n\n</think>\n\n" % text
        return "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % ft_prompt(text)

    # -- modelo -----------------------------------------------------------
    def _encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def _feed(self, ids):
        """Procesa ids con la cache actual y devuelve los logits de cada posicion."""
        return self.model(self.mx.array(ids)[None], cache=self.cache)[0]

    def _choose(self, prefix, cands):
        """
        Elige la continuacion prefix + c de mayor probabilidad. Cada candidato se tokeniza junto con
        el JSON ya escrito (self.gen), porque el tokenizador une fronteras como ' ["'; se comparan las
        probabilidades desde el primer token en que difieren las tokenizaciones.

        v10: los candidatos se recorren con una busqueda de costo uniforme sobre su trie de tokens (trie_best),
        que comparte los prefijos comunes y deja sin evaluar las ramas que ya no pueden ganar. Con
        exhaustive=True se evalua cada candidato completo, como hasta v9 (parser_bnb_check.py compara ambos).
        """
        mx = self.mx
        full = [self._encode(self.gen + prefix + c) for c in cands]
        L = len(self.gen_ids)
        k = min(min(next((i for i, (x, y) in enumerate(zip(f, self.gen_ids)) if x != y), min(len(f), L))
                    for f in full), L)
        k = max(k, 1)
        if self.exhaustive:
            return self._choose_all(prefix, cands, full, k)
        base = self.gen_ids[k - 1]
        last = getattr(self, "_last_lp", None)
        if k == L and last is not None:
            cur = [base]                           # la cache ya tiene todo gen_ids y su ultima distribucion
        else:
            self.trim(self.cache, L - (k - 1))
            cur, last = [], None
        state = {"last": last}

        def feed(want):
            c = 0
            while c < len(cur) and c < len(want) and cur[c] == want[c]:
                c += 1
            if c == len(want):
                c -= 1                             # ya estaba: se repite el ultimo token para tener su distribucion
            self.trim(self.cache, len(cur) - c)
            del cur[c:]
            out = self._feed(want[c:]).astype(mx.float32)          # en bf16 el log-softmax pierde unidades
            lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
            cur.extend(want[c:])
            self.calls += 1
            state["last"] = lp[-1]
            return c, lp

        def rows(chain, m0):
            want = [base] + list(chain)
            if m0 == len(chain) and cur == want and state["last"] is not None:
                return [np.array(state["last"])]
            c, lp = feed(want)                     # lp[j]: distribucion tras chain[:c + j]
            assert c <= m0, (c, m0)
            return [np.array(lp[m - c]) for m in range(m0, len(chain) + 1)]

        j = trie_best([f[k:] for f in full], rows)
        best, best_ids = cands[j], full[j]
        want = [base] + list(best_ids[k:])
        if cur != want:
            feed(want)
        self._last_lp = state["last"]
        self.gen += prefix + best
        self.gen_ids = best_ids
        return best

    def _choose_all(self, prefix, cands, full, k):
        """Evaluacion exhaustiva (hasta v9): una pasada del modelo por candidato."""
        mx = self.mx
        L = len(self.gen_ids)
        self.trim(self.cache, L - (k - 1))
        best, best_s = None, -np.inf
        for c, f in zip(cands, full):
            out = self._feed(f[k - 1:]).astype(mx.float32)          # en bf16 el log-softmax pierde unidades
            lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
            tgt = mx.array(f[k:])[:, None]
            s_ = float(mx.sum(mx.take_along_axis(lp[:-1], tgt, axis=-1))) if len(f) > k else 0.0
            self.trim(self.cache, len(f) - (k - 1))
            self.calls += 1
            if s_ > best_s:
                best, best_s, best_ids = c, s_, f
        self._feed(best_ids[k - 1:])
        self._last_lp = None
        self.gen += prefix + best
        self.gen_ids = best_ids
        return best

    def _reuse_prefix(self, ids):
        """
        v10: el catalogo del prompt es igual en todas las preguntas, asi que su cache KV se calcula una sola vez
        y cada pregunta arranca de ella: solo se procesa la pregunta. Devuelve cuantos tokens de ids ya estan en
        la cache. El prefijo fijo se procesa siempre igual (solo, en una pasada), por lo que el marco de un texto
        no depende de que preguntas se analizaron antes. Con exhaustive=True no se reusa nada, como hasta v9.
        """
        if self.exhaustive:
            self.cache, self.base_ids = self.make_cache(self.model), None
            return 0
        if getattr(self, "base_ids", None) is None:
            a, b = self._encode(self.prompt("a")), self._encode(self.prompt("¿Z"))
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self.base_ids = a[:n]
            self.cache = self.make_cache(self.model)
            self._feed(self.base_ids)
        n = len(self.base_ids)
        if len(ids) <= n or ids[:n] != self.base_ids:        # texto que cambia la tokenizacion del prefijo
            self.cache, self.base_ids = self.make_cache(self.model), None
            return 0
        self.trim(self.cache, self.cache[0].offset - n)
        return n

    # -- analisis -----------------------------------------------------------
    def parse(self, text, today=None):
        """
        Cada eleccion puntua el valor junto con el texto fijo que le sigue hasta el proximo valor
        (por ejemplo 'menor", "vars": ['), porque el tokenizador une comillas y comas.
        """
        self.why = None
        norm = normalize(text)
        t = correct_typos(norm)
        win = find_window(t, self.cal, today)          # fechas por reglas
        if win is None:
            self.why = "ventana"
            return None
        d0, d1 = win
        ids = self._encode(self.prompt(fix_typos(text)))
        self._last_lp = None
        c = self._reuse_prefix(ids)
        self._feed(ids[c:])
        self.gen = '{"op": "'
        self.gen_ids = self._encode(self.gen)
        self._feed(self.gen_ids)
        ev = text_evidence(t, norm, text) if self.evidence else {"ratio": False, "named": [], "codes": [],
                                                                  "money": False, "sense": None, "named_vars": []}
        self.ev = ev
        must = [CODE_ES[c] for c in ev["codes"]]
        ops = list(OPS_ES)
        if ev["ratio"]:
            ops = ["cociente"]
        elif len(must) >= 2:
            ops = ["varios"]
        elif len(ev["named"]) == 1:
            ops = [o for o in ops if o not in ("mayor", "menor")]
        if ev["sense"] and len(ops) > 1:
            ops = [o for o in ops if o != ("menor" if ev["sense"] == "up" else "mayor")]
        op = self._choose("", ['%s", "vars": [' % o for o in ops]).split('"')[0]
        if op == "cociente":
            nums = ["cosecha_total", "cosecha_clase_a", "cosecha_clase_b"]
            dens = ["consumo_calefaccion", "consumo_electricidad_total"]
            v = self._choose("", ['"%s", "%s"], "comps": [' % (a, b) for a in nums for b in dens])
            names = re.findall(r'"(\w+)"', v)[:2]
        else:
            names = []
            more = op == "varios"
            pool = list(VARS_ES)
            if not more and len(must) == 1:
                pool = must                          # el codigo escrito en el texto es la variable
            elif not more and ev["money"]:
                pool = MONEY_VARS
            elif more:
                named = list(dict.fromkeys(must + [CODE_ES[c] for c in ev["named_vars"]]))
                if len(named) >= 2:
                    pool = named                     # una lista solo trae variables que el texto nombra
            while True:
                free = [k for k in pool if k not in names]
                pend = [k for k in must if k not in names] if more else []
                # no se cierra la lista mientras falte una variable nombrada por su codigo
                cands = ['"%s"], "comps": [' % k for k in free if not [p for p in pend if p != k]]
                if more and len(names) < 5:
                    # la lista sigue solo si despues de esta variable queda otra disponible
                    cands += ['"%s", ' % k for k in free if len(free) > 1]
                if not cands:
                    cands = ['"%s"], "comps": [' % k for k in free] or ['"%s"], "comps": [' % k for k in VARS_ES
                                                                         if k not in names]
                c = self._choose("", cands)
                names.append(re.findall(r'"(\w+)"', c)[0])
                if c.endswith("["):
                    break
        codes = [VARS_ES[n] for n in names]
        # compartimentos: una variable exterior solo existe en Exterior
        tail = '], "tipo": "'
        if any(c in EXTERIOR_VARS for c in codes):
            comps_c = ['"%s"' % EXTERIOR]
        elif op in ("mayor", "menor"):
            comps_c = ['"todos"'] + ['"%s", "%s"' % (a, b) for a in COMPARTMENTS for b in COMPARTMENTS if a != b]
        elif op == "varios" and len(codes) == 1:
            comps_c = ['"todos"']
        else:
            comps_c = ['"%s"' % c for c in COMPARTMENTS]
        cs = re.findall(r'"(\w+)"', self._choose("", [c + tail for c in comps_c])[:-len(tail)])
        comps = COMPARTMENTS if cs == ["todos"] else cs
        five = VAR[codes[0]].freq == "5min"
        if op == "cociente":
            tipos = ["total_del_periodo"]
        elif op in ("varios", "mayor", "menor"):
            tipos = ["promedio_diario", "maximo_del_dia", "minimo_del_dia"] if five else \
                ["total_del_periodo", "promedio_diario"]
        else:
            tipos = TIPOS_5MIN if five else TIPOS_DIA
        if op == "valor" and five and d0 == d1 and ASKS_TIME.search(t) and not ASKS_MIN.search(t):
            tipos = ["hora_del_maximo"]
        nums = _numbers(t)
        if not nums:
            tipos = [x for x in tipos if not x.startswith("horas")]
        tipo = TIPO_CODE[self._choose("", ['%s", "umbral": ' % x for x in tipos]).split('"')[0]]
        thr = thr2 = None
        if tipo.startswith("horas"):
            if tipo == "horas_fuera_de_rango":
                cands = ['[%g, %g]}' % (a, b) for a in nums for b in nums if a < b] + ["null}"]
            else:
                cands = ['[%g]}' % a for a in nums] + (["null}"] if not nums else [])
            u = self._choose("", cands)
            vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", u)]
            if tipo == "horas_fuera_de_rango":
                thr, thr2 = (vals[0], vals[1]) if len(vals) == 2 else BANDS.get(codes[0], (None, None))
            elif vals:
                thr = vals[0]
            if thr is None:
                self.why = "umbral"
                return None
        return self._frame(OPS_ES[op], codes, comps, tipo, d0, d1, thr, thr2)

    def _kind(self, var, tipo, d0, d1):
        five = VAR[var].freq == "5min"
        if tipo == "total":
            return "period_sum"
        if tipo == "promedio":
            if not five:
                return "period_mean"
            if d0 == d1:
                return "day_mean"
            return "week_mean" if d1 - d0 == 6 else "period_mean"
        return {"maximo": "day_max", "minimo": "day_min", "hora_del_maximo": "time_max",
                "dia_del_maximo": "argmax_day", "horas_fuera_de_rango": "hours_outside",
                "horas_por_encima": "hours_above", "horas_por_debajo": "hours_below"}[tipo]

    def _frame(self, op, codes, comps, tipo, d0, d1, thr, thr2):
        if op == "ratio":
            c = comps[0]
            return op, [Part(c, codes[0], d0, d1, "period_sum"), Part(c, codes[1], d0, d1, "period_sum")]
        if op in ("argmax", "argmin"):
            k = self._kind(codes[0], tipo, d0, d1)
            return op, [Part(c, codes[0], d0, d1, k) for c in comps]
        if op == "multi":
            if len(comps) > 1:
                k = self._kind(codes[0], tipo, d0, d1)
                return op, [Part(c, codes[0], d0, d1, k, key=c) for c in comps]
            return op, [Part(comps[0], v, d0, d1, self._kind(v, tipo if VAR[v].freq == "5min" else "total", d0, d1),
                             key=v) for v in codes]
        k = self._kind(codes[0], tipo, d0, d1)
        return op, [Part(comps[0], codes[0], d0, d1, k, thr=thr, thr2=thr2 if k == "hours_outside" else None)]

    def parse_key(self, text, today=None):
        r = self.parse(text, today)
        self.mx.clear_cache()                 # sin esto el cache de buffers de MLX crece ~10 GB en una pasada larga
        return None if r is None else frame_key(*normalize_frame(r[0], r[1]), self.S)
