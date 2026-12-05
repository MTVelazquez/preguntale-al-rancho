# -*- coding: utf-8 -*-
"""
Un rancho con invernadero y campo abierto: a qué parte del rancho va una pregunta.

Modelo. El rancho es un árbol con raíz «Rancho» y dos hijos: el invernadero (árbol de ctxopt) y el campo abierto
(árbol de granja). Una pregunta de un solo dominio le da utilidad cero a todas las opciones del otro subárbol. La DP
maximiza la utilidad y, entre empates, minimiza el costo, así que nunca abre un subárbol de utilidad cero. Resolver
la mochila sobre el árbol unido es entonces lo mismo que resolverla sobre el subárbol de la pregunta, más el
encabezado de la raíz (tests/tests_rancho.py lo comprueba contra la DP de ctxopt). Basta decidir el dominio antes de
la DP. Decidirlo cuesta dos analizadores por reglas y unas expresiones regulares: milisegundos y ningún modelo.

Política (versión 2.1, del 2 dic 2026, después de los controles de otra mano: docs/rancho.md, sección 2).
Dos señales fuertes, que se leen en el texto, y una débil:
  1. nombre    el texto nombra un compartimento del invernadero, o un lote, una estación o un sector del campo
  2. palabra   el texto dice «invernadero», «compartimento», «tomate»... o «lote», «parcela», «maíz», «campo»...
  3. dato      la parte reconoce en el texto un dato suyo (una variable o una salida de modelo) y el texto no
               trae un año que quede fuera de su registro. Si además su analizador arma el marco completo, la
               señal se reporta como «marco». Si no, como «variable», y el motor de esa parte dice qué falta.
Si las señales fuertes apuntan a un solo dominio, ese es. Si apuntan a los dos la pregunta es mixta y el sistema no
la responde de un jalón: pide una pregunta por parte del rancho. Sin señales fuertes decide el dato. Si las dos
partes lo reconocen (por ejemplo «dime la radiación de la semana pasada»), el sistema pregunta «¿del invernadero o
del campo abierto?», aunque solo una de las dos arme el marco completo. Si ninguna lo reconoce, lo dice.

En la versión 1 la señal débil era «solo un analizador arma el marco». Con preguntas de otra mano eso falló de dos
formas: mandaba al invernadero una pregunta ambigua cuando al campo le faltaba un detalle (el lote o la
estadística), y decía «no entendí» cuando una sola parte reconocía el dato pero le faltaba algo.

Límite conocido. Los dos conjuntos de datos son de fuentes y años distintos (el invernadero es el AGC 2019 y el
campo es el ciclo 2026 del rancho ficticio). Una fecha explícita ayuda al nivel 3 más de lo que ayudaría en
un rancho con los dos registros en las mismas fechas. Por eso experiments/rancho_ruta.py reporta aparte cuántas
preguntas deciden los niveles 1 y 2, que no miran fechas.
"""
import re
import time

INVERNADERO, CAMPO = "invernadero", "campo"
NOMBRE, PALABRA, MARCO, VARIABLE = "nombre", "palabra", "marco", "variable"
MIXTA, AMBIGUA, NINGUNO = "mixta", "ambigua", "ninguno"
NIVELES = (NOMBRE, PALABRA, MARCO)

PAL_INVERNADERO = (r"\binvernaderos?\b|\bcompartim[ei]entos?\b|\btomates?\b|\bjitomates?\b|\bcalefaccion\b")
PAL_CAMPO = (r"\bcampo abierto\b|\ba cielo abierto\b|\bparcelas?\b|\blotes?\b|\bmaiz\b|\bmilpa\b|\bforrajes?\b|"
             r"\bsatelite\b|\bsatelital(?:es)?\b|\bsentinel\b|\bradar\b|\bndvi\b|\bndmi\b|\bcampo\b|\bgranja\b")
# razones con las que el analizador del invernadero falla sin haber encontrado qué medir
SIN_DATO_INVERNADERO = ("medida", "lluvia", None)
# «ventana» sale antes de buscar la variable: con ella hay que ver aparte si el texto trae una variable del invernadero
ANTES_DE_LA_VARIABLE = ("ventana",)
ANIO = r"\b(?:19|20)\d{2}\b"
MESES = {m: i + 1 for i, m in enumerate(("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                                         "septiembre", "octubre", "noviembre", "diciembre"))}
MESES["setiembre"] = 9
MES = r"\b(%s)\b" % "|".join(MESES)
ACLARA = {
    AMBIGUA: "La pregunta se puede leer en las dos partes del rancho. ¿Es del invernadero o del campo abierto?",
    MIXTA: "La pregunta mezcla el invernadero y el campo abierto. Haz una pregunta por cada parte del rancho.",
    NINGUNO: "No entendí la pregunta en ninguna de las dos partes del rancho.",
}


class Enrutador:
    """Decide el dominio de una pregunta con los analizadores por reglas de los dos dominios. No carga modelos."""

    def __init__(self, reglas_invernadero, analizador_campo):
        from ctxopt import nlparse
        self.reglas, self.A = reglas_invernadero, analizador_campo
        # fecha de consulta por omisión: el último día con datos del registro de cada parte del rancho
        self.hoy = {INVERNADERO: (getattr(reglas_invernadero, "S", None) or [None])[-1],
                    CAMPO: (getattr(analizador_campo, "S", None) or [None])[-1]}
        self.anios = {d: {str(x)[:4] for x in (getattr(a, "S", None) or [])}
                      for d, a in ((INVERNADERO, reglas_invernadero), (CAMPO, analizador_campo))}
        self.meses = {d: {int(str(x)[5:7]) for x in (getattr(a, "S", None) or []) if str(x)[5:7].isdigit()}
                      for d, a in ((INVERNADERO, reglas_invernadero), (CAMPO, analizador_campo))}
        self._checker_campo = None
        self._norm, self._comps, self._exterior = nlparse.normalize, nlparse.find_comps, nlparse.EXTERIOR

    @classmethod
    def abrir(cls, dias_invernadero, motor_campo):
        """dias_invernadero: day_str del árbol del invernadero. motor_campo: granja.seleccion.abrir()."""
        from ctxopt import nlparse
        from granja.analizador import Analizador
        return cls(nlparse.RuleParser(dias_invernadero), Analizador.desde_motor(motor_campo))

    # ------------------------------------------------------------------
    def senales(self, texto, hoy_invernadero=None, hoy_campo=None):
        """Lo que cada nivel ve en el texto: {nivel: {"invernadero": bool, "campo": bool}} y los marcos."""
        norm = self._norm(texto)
        comps = [c for c in self._comps(norm, texto) if c != self._exterior]
        _, lotes, ests, secs, _ = self.A.prepara(texto)
        try:
            k_inv = self.reglas.parse_key(texto, hoy_invernadero)
        except Exception:                                # noqa: BLE001  una pregunta ajena no debe tirar al enrutador
            k_inv = None
        r = self.A.analizar(texto, hoy_campo)
        why = getattr(self.reglas, "why", None) if k_inv is None else None
        # dato reconocido: el analizador del invernadero pasó de «qué medir», y el del campo ve una variable o modelo
        dato_inv = k_inv is not None or (why not in SIN_DATO_INVERNADERO and
                                         (why not in ANTES_DE_LA_VARIABLE or self._variable_invernadero(texto)))
        dato_campo = r.clave is not None or self._dato_campo(texto, hoy_campo)
        # un año o un mes que la parte no tiene en su registro la deja fuera
        anios = set(re.findall(ANIO, norm))
        meses = {MESES[m] for m in re.findall(MES, norm)}
        fuera = {d: (bool(anios) and bool(self.anios[d]) and not (anios & self.anios[d])) or
                    (bool(meses) and bool(self.meses[d]) and not (meses & self.meses[d])) for d in (INVERNADERO, CAMPO)}
        return {
            "dato": {INVERNADERO: dato_inv and not fuera[INVERNADERO], CAMPO: dato_campo and not fuera[CAMPO]},
            NOMBRE: {INVERNADERO: bool(comps), CAMPO: bool(lotes or ests or secs)},
            PALABRA: {INVERNADERO: re.search(PAL_INVERNADERO, norm) is not None,
                      CAMPO: re.search(PAL_CAMPO, norm) is not None},
            MARCO: {INVERNADERO: k_inv is not None, CAMPO: r.clave is not None},
            "marcos": {INVERNADERO: k_inv, CAMPO: r.clave},
            "por_que": {INVERNADERO: why, CAMPO: r.por_que if r.clave is None else None},
        }

    @staticmethod
    def _variable_invernadero(texto):
        """El texto trae una variable del invernadero (lo que el analizador busca después de la fecha)."""
        from ctxopt import nlparse as N
        t = N.correct_typos(N.normalize(texto))
        try:
            return bool(N.base_vars(t)) or N.find_measure(t)[1] is not None
        except Exception:                                # noqa: BLE001
            return False

    def _dato_campo(self, texto, hoy):
        """El campo reconoce en el texto una variable de su catálogo o una salida de modelo."""
        try:
            if self._checker_campo is None:
                from granja import consenso as gcons
                self._checker_campo = gcons.Checker(self.A)
            ev = self._checker_campo.evidence(texto, hoy)
        except Exception:                                # noqa: BLE001  analizadores de prueba o texto raro
            return False
        return bool(ev.get("variables") or ev.get("codigos") or ev.get("nombre_modelo") or ev.get("pide_modelo"))

    def decidir(self, texto, hoy_invernadero=None, hoy_campo=None, hasta=MARCO, por_omision=False):
        """
        Devuelve {"dominio": invernadero | campo | None, "por": nombre | palabra | marco | mixta | ambigua | ninguno,
        "aclaracion": texto para el usuario si no hay dominio, "senales": ..., "hoy": ..., "ms": ...}.
        hasta: último nivel que se consulta (para medir qué decide cada nivel).
        por_omision: si no viene una fecha de consulta, cada parte usa el último día de su registro. Así se
        entiende «ayer» en las dos partes (es lo que hace el programa. Las mediciones pasan la fecha de cada texto).
        """
        t0 = time.perf_counter()
        if por_omision:
            hoy_invernadero, hoy_campo = hoy_invernadero or self.hoy[INVERNADERO], hoy_campo or self.hoy[CAMPO]
        s = self.senales(texto, hoy_invernadero, hoy_campo)
        fuertes = (NOMBRE,) if hasta == NOMBRE else (NOMBRE, PALABRA)
        fa = [n for n in fuertes if s[n][INVERNADERO]]
        fc = [n for n in fuertes if s[n][CAMPO]]
        dominio, por = None, None
        if fa and fc:
            por = MIXTA
        elif fa or fc:
            dominio, por = (INVERNADERO if fa else CAMPO), (fa or fc)[0]
        elif hasta == MARCO:
            a, c = s["dato"][INVERNADERO], s["dato"][CAMPO]
            if a and c:
                por = AMBIGUA
            elif a or c:
                dominio = INVERNADERO if a else CAMPO
                por = MARCO if s[MARCO][dominio] else VARIABLE
            else:
                por = NINGUNO
        else:
            por = NINGUNO
        return {"dominio": dominio, "por": por, "aclaracion": None if dominio else ACLARA[por], "senales": s,
                "hoy": {INVERNADERO: hoy_invernadero, CAMPO: hoy_campo}, "ms": 1000 * (time.perf_counter() - t0)}
