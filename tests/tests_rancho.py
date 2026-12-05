#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests_rancho.py  Pruebas de rancho/ruta.py: el lema del subárbol de utilidad cero y la política del enrutador.
Uso:  .venv/bin/python tests/tests_rancho.py     (o  python3 -m pytest -q tests/tests_rancho.py)
Las pruebas con datos reales buscan el AGC 2019 en $AGC_DIR o en data/agc2019. El campo es el rancho ficticio
(granja/rancho_ficticio.py). Se omiten con aviso si no están. Al final se imprime un resumen.
"""
import os
import random
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from ctxopt import knapsack  # noqa: E402
from ctxopt.knapsack import Instance  # noqa: E402
from rancho import ruta  # noqa: E402
from tests import random_instance  # noqa: E402

DATA = os.environ.get("AGC_DIR", os.path.join(ROOT, "data", "agc2019"))


class Skip(Exception):
    pass


# ---------------------------------------------------------------------------
# lema: la DP sobre el árbol unido es la DP sobre el subárbol de la pregunta
# ---------------------------------------------------------------------------
def unir(a, b, costo_raiz):
    """Raíz «Rancho» (una opción, utilidad 0) con dos hijos: a tal cual y b con todas sus utilidades en cero."""
    par = [-1] + [0 if p < 0 else int(p) + 1 for p in a.parent] + \
        [0 if p < 0 else int(p) + 1 + a.n for p in b.parent]
    ptr = [0, 1] + [int(x) + 1 for x in a.opt_ptr[1:]] + [int(x) + 1 + a.N for x in b.opt_ptr[1:]]
    oc = [costo_raiz] + [int(c) for c in a.opt_cost] + [int(c) for c in b.opt_cost]
    ou = [0] + [int(u) for u in a.opt_util] + [0] * b.N
    return Instance(par, ptr, oc, ou, list(range(len(oc))))


def test_subarbol_de_utilidad_cero_no_se_abre():
    rng = random.Random(7)
    abiertos = 0
    for _ in range(300):
        a = random_instance(rng, rng.randint(1, 14))
        b = random_instance(rng, rng.randint(1, 14))
        cr = rng.randint(0, 6)
        B = rng.randint(0, 60)
        junto = knapsack.solve(unir(a, b, cr), B)
        solo = knapsack.solve(a, B - cr) if B >= cr else {"util": 0, "cost": 0}
        assert junto["util"] == solo["util"], (junto["util"], solo["util"])
        assert junto["cost"] == (solo["cost"] + cr if solo["util"] > 0 else 0)
        assert all(int(o) <= a.N for o in junto["opts"]), "abrió una opción del subárbol de utilidad cero"
        abiertos += junto["util"] > 0
    assert abiertos > 100                                  # la prueba no es vacía


# ---------------------------------------------------------------------------
# política del enrutador con analizadores de mentira (sin datos)
# ---------------------------------------------------------------------------
class _Reglas:
    def __init__(self, entiende):
        self.entiende, self.why = entiende, "medida"

    def parse_key(self, texto, hoy=None):
        return "marco_inv" if self.entiende(texto) else None


class _Res:
    def __init__(self, clave):
        self.clave, self.por_que = clave, None if clave else "variable ambigua"


class _Campo:
    LOTES = ("l7", "l12")

    def __init__(self, entiende):
        self.entiende = entiende

    def prepara(self, texto):
        t = texto.lower()
        return t, [x for x in self.LOTES if x in t.split()], [], [], None

    def analizar(self, texto, hoy=None):
        return _Res("marco_campo" if self.entiende(texto) else None)


def _enrutador(inv=lambda t: False, campo=lambda t: False):
    return ruta.Enrutador(_Reglas(inv), _Campo(campo))


def test_nombre_decide_antes_que_todo():
    E = _enrutador(inv=lambda t: True, campo=lambda t: True)
    r = E.decidir("¿Cuál fue la temperatura de Digilog ayer?")
    assert (r["dominio"], r["por"]) == (ruta.INVERNADERO, ruta.NOMBRE)
    r = E.decidir("¿Cuál fue la temperatura en l7 ayer?")
    assert (r["dominio"], r["por"]) == (ruta.CAMPO, ruta.NOMBRE)


def test_palabra_decide_si_no_hay_nombre():
    E = _enrutador(inv=lambda t: True, campo=lambda t: True)
    r = E.decidir("¿Cuál fue la temperatura promedio del invernadero ayer?")
    assert (r["dominio"], r["por"]) == (ruta.INVERNADERO, ruta.PALABRA)
    r = E.decidir("¿Cuál fue la temperatura promedio en la parcela ayer?")
    assert (r["dominio"], r["por"]) == (ruta.CAMPO, ruta.PALABRA)
    r = E.decidir("¿Cómo va el maíz según el satélite?")
    assert (r["dominio"], r["por"]) == (ruta.CAMPO, ruta.PALABRA)


def test_marco_decide_al_final():
    E = _enrutador(inv=lambda t: "kwh" in t, campo=lambda t: "lluvia" in t)
    assert E.decidir("¿Cuántos kwh se gastaron ayer?")["dominio"] == ruta.INVERNADERO
    assert E.decidir("¿Cuánta lluvia cayó ayer?")["dominio"] == ruta.CAMPO
    assert E.decidir("¿Cuánta lluvia cayó ayer?")["por"] == ruta.MARCO


def test_ambigua_pregunta_al_usuario():
    E = _enrutador(inv=lambda t: True, campo=lambda t: True)
    r = E.decidir("¿Cuál fue la temperatura promedio ayer?")
    assert r["dominio"] is None and r["por"] == ruta.AMBIGUA and "invernadero o del campo" in r["aclaracion"]


def test_mixta_no_se_responde_de_un_jalon():
    E = _enrutador(inv=lambda t: True, campo=lambda t: True)
    r = E.decidir("¿Hizo más calor en Digilog o en l12 ayer?")
    assert r["dominio"] is None and r["por"] == ruta.MIXTA
    r = E.decidir("Compara el riego del invernadero con el del maíz")
    assert r["dominio"] is None and r["por"] == ruta.MIXTA
    r = E.decidir("¿Gastó más agua Digilog o el lote de maíz?")       # nombre de un lado y palabra del otro
    assert r["dominio"] is None and r["por"] == ruta.MIXTA


def test_ninguno_lo_dice():
    r = _enrutador().decidir("¿Quién ganó el partido de ayer?")
    assert r["dominio"] is None and r["por"] == ruta.NINGUNO and r["aclaracion"]


def test_un_analizador_que_truena_no_tira_al_enrutador():
    class Truena(_Reglas):
        def parse_key(self, texto, hoy=None):
            raise ValueError("fecha fuera del registro")
    E = ruta.Enrutador(Truena(lambda t: True), _Campo(lambda t: True))
    assert E.decidir("¿Cuánta lluvia cayó ayer?")["dominio"] == ruta.CAMPO


def test_hasta_palabra_no_consulta_los_marcos():
    E = _enrutador(inv=lambda t: True, campo=lambda t: False)
    r = E.decidir("¿Cuántos kwh se gastaron ayer?", hasta=ruta.PALABRA)
    assert r["dominio"] is None                            # solo el marco lo habría decidido
    r = E.decidir("¿Cuánto regó el invernadero ayer?", hasta=ruta.NOMBRE)
    assert r["dominio"] is None                            # solo la palabra lo habría decidido
    assert E.decidir("¿Cuánto regó el invernadero ayer?", hasta=ruta.PALABRA)["dominio"] == ruta.INVERNADERO


# ---------------------------------------------------------------------------
# versión 2: la señal débil es el dato reconocido, no el marco completo
# ---------------------------------------------------------------------------
def _v2(why_inv="medida", dato_campo=False, inv=lambda t: False, campo=lambda t: False):
    E = _enrutador(inv=inv, campo=campo)
    E.reglas.why = why_inv
    E._dato_campo = lambda texto, hoy: dato_campo
    return E


def test_dato_reconocido_por_las_dos_partes_es_ambigua():
    # ninguna arma el marco completo (al invernadero le falta el compartimento y al campo la estadística)
    r = _v2(why_inv="compartimento", dato_campo=True).decidir("dime la radiación de la semana pasada")
    assert r["dominio"] is None and r["por"] == ruta.AMBIGUA
    # una sola arma el marco: sigue siendo ambigua, porque la otra también reconoce el dato
    r = _v2(dato_campo=True, inv=lambda t: True).decidir("¿cuánto se regó este mes?")
    assert r["dominio"] is None and r["por"] == ruta.AMBIGUA


def test_dato_de_una_sola_parte_va_a_esa_parte():
    r = _v2(why_inv="medida", dato_campo=True).decidir("¿en qué fecha se alcanzó la etapa VT?")
    assert (r["dominio"], r["por"]) == (ruta.CAMPO, ruta.VARIABLE)        # el motor del campo dirá qué falta
    r = _v2(why_inv="compartimento", dato_campo=False).decidir("¿qué día estuvo más alto el CO2 del aire?")
    assert (r["dominio"], r["por"]) == (ruta.INVERNADERO, ruta.VARIABLE)
    r = _v2(why_inv="medida", dato_campo=False).decidir("¿quién ganó el partido?")
    assert r["dominio"] is None and r["por"] == ruta.NINGUNO


def test_un_anio_fuera_del_registro_descarta_esa_parte():
    E = _v2(dato_campo=True, inv=lambda t: True)
    E.anios = {ruta.INVERNADERO: {"2019", "2020"}, ruta.CAMPO: {"2025", "2026"}}
    assert E.decidir("¿cuál fue la radiación del 10 de julio de 2026?")["dominio"] == ruta.CAMPO
    assert E.decidir("¿cuál fue la radiación del 10 de marzo de 2020?")["dominio"] == ruta.INVERNADERO
    assert E.decidir("¿cuál fue la radiación de ayer?")["por"] == ruta.AMBIGUA
    assert E.decidir("¿cuál fue la radiación del 10 de marzo de 2031?")["por"] == ruta.NINGUNO


def test_revisor_arma_el_dato_y_el_prompt():
    from rancho import revisor as rev
    ctx = "Granja\nlote X\nCálculo: total de lluvia del 2026-11-16 al 2026-11-22 = 12.3 mm"
    assert rev.dato_campo(ctx) == "Cálculo: total de lluvia del 2026-11-16 al 2026-11-22"
    assert rev.dato_campo("sin línea de cálculo") is None and rev.dato_campo(None) is None
    p1, p2 = rev.prompt("¿Cuánto llovió?", "total de lluvia", hoy="2026-11-23"), rev.prompt("¿Cuánto llovió?", "total de lluvia", True)
    assert "Fecha de consulta: 2026-11-23" in p1 and "Fecha de consulta" not in p2
    assert p1.index("A) " + rev.SI) < p1.index("B) " + rev.NO) and p2.index("A) " + rev.NO) < p2.index("B) " + rev.SI)
    assert rev.TAU <= 0


# ---------------------------------------------------------------------------
# con datos reales: las preguntas canónicas de cada dominio van a su dominio
# ---------------------------------------------------------------------------
_REAL = {}


def _real():
    if "E" not in _REAL:
        if not os.path.isdir(DATA):
            raise Skip("sin datos del AGC 2019")
        try:
            from rancho import sistema
            _REAL["E"] = sistema.enrutador()
            from granja import seleccion
            _REAL["M"] = seleccion.abrir()
        except Skip:
            raise
        except Exception as e:                           # noqa: BLE001
            raise Skip("no se pudo abrir el campo (%s)" % type(e).__name__)
    return _REAL["E"], _REAL["M"]


def test_canonicas_del_invernadero_van_al_invernadero():
    E, _ = _real()
    from ctxopt import data, queries
    qs = queries.generate_econ(data.load(DATA, econ=True)) + queries.generate(data.load(DATA))
    assert len(qs) == 100
    mal = [q.qid for q in qs if E.decidir(q.text)["dominio"] != ruta.INVERNADERO]
    assert not mal, mal


def test_canonicas_del_campo_van_al_campo():
    E, M = _real()
    qs = M.preguntas("diseno", con_verificacion=True)
    assert len(qs) == 90                                 # el rancho ficticio no trae las 30 de los modelos del campo
    mal = [q.qid for q in qs if E.decidir(q.text)["dominio"] != ruta.CAMPO]
    assert not mal, mal


def test_preguntas_sin_dominio_piden_aclaracion():
    E, _ = _real()
    for texto in ("¿Cuál fue la radiación de ayer?", "¿Cuál fue la temperatura máxima de ayer?"):
        r = E.decidir(texto, por_omision=True)
        assert r["dominio"] is None and r["por"] == ruta.AMBIGUA, (texto, r["dominio"], r["por"])
    r = E.decidir("¿Cuál fue la temperatura promedio ayer?", por_omision=True)     # el campo no guarda el promedio
    assert r["dominio"] == ruta.INVERNADERO and r["por"] == ruta.MARCO


def test_preguntas_de_otra_mano_que_fallaba_la_version_1():
    """Del primer juego de controles de otra mano (ya corrido, ahora diseño)."""
    E, _ = _real()
    for texto in ("Dime la radiación de la semana pasada.", "¿Cuánto se regó este mes?"):
        r = E.decidir(texto, por_omision=True)
        assert r["dominio"] is None and r["por"] == ruta.AMBIGUA, (texto, r["dominio"], r["por"])
    r = E.decidir("¿En qué fecha se alcanzó la etapa VT?", por_omision=True)
    # desde la sección 16 de docs/diseno_granja.md el campo arma el marco de toda la granja (antes, solo la variable)
    assert (r["dominio"], r["por"]) == (ruta.CAMPO, ruta.MARCO)
    r = E.decidir("¿Qué día de abril de 2020 estuvo más alto el CO2 del aire?", por_omision=True)
    assert (r["dominio"], r["por"]) == (ruta.INVERNADERO, ruta.VARIABLE)
    r = E.decidir("suma el riego del invernadero y el del campo de la semana pasada", por_omision=True)
    assert r["dominio"] is None and r["por"] == ruta.MIXTA


# ---------------------------------------------------------------------------
def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = skips = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            status = "ok"
        except Skip as e:
            status, skips = "omitida (%s)" % e, skips + 1
        except Exception:
            status, fails = "FALLA", fails + 1
            traceback.print_exc()
        print("%-6s %-55s %6.2f s" % (status, name, time.time() - t0), flush=True)
    print("%d pruebas, %d fallas, %d omitidas, %.1f s" % (len(tests), fails, skips, time.time() - t_all))
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
