#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app/nuestro.py  Vista de solo nuestro sistema, para probarlo en vivo: el programa del rancho (rancho/sistema.py)
con su enrutador, la lectura de la pregunta, la DP con precómputo, Qwen3-1.7B, el verificador y el revisor.

Dibuja la red completa del rancho (invernadero y campo, unos 85 mil nodos) y, por cada pregunta, devuelve los
nodos por los que pasó: la parte del rancho, el camino hasta el dato, los candidatos con utilidad, lo que eligió
la DP y el nodo cuyo subárbol podó el precómputo. No corre los otros métodos ni el RAG.

Dos ventanas:
  /            el proceso: la red y la animación de por dónde pasó la pregunta
  /vivo        tiempo real: la respuesta se escribe token por token, con el tiempo de cada fase
En las dos se elige la caché KV de la respuesta: normal o TurboQuant (ctxopt/turboquant.py) de 6 bits (claves 8,
valores 4), 5 bits (claves 8, valores 2) o 4 bits en todo, como el paper.

Calentador: si pasan CALIENTA_CADA segundos sin preguntas, una pasada de 256 tokens por cada modelo (Qwen3-1.7B que
responde, su copia con LoRA que lee la pregunta y Qwen3-4B) vuelve a tocar sus pesos. Así macOS no los manda a disco y la
primera pregunta después de una pausa no tarda segundos de más. Solo corre con el servidor libre.

Uso:  .venv/bin/python app/nuestro.py [--port 8773] [--sin-calentador]
Abre  http://localhost:8773
"""
import argparse
import base64
import collections
import json
import math
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
RUTAS = {"/fonts/": os.path.join(ROOT, "app", "static", "fonts"), "/img/": os.path.join(ROOT, "app", "static", "img")}
RADIO = [0.0, 0.15, 0.42, 0.64, 0.83, 1.0]
CALIENTA_CADA = 15.0                                # segundos sin preguntas antes de calentar los modelos          # radio de cada profundidad en la red
TIPOS = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".jpg": "image/jpeg", ".ttf": "font/ttf", ".json": "application/json"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jsonable(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return jsonable(vars(x))
    return x


# Tokens que procesa cada modelo Qwen3 en una pregunta, con el mismo método de la comparación contra el mercado
# (experiments/contra_mercado.py): cada pasada de más de un token es entrada, las de un token son generación, y el
# prefijo fijo del analizador que se reutiliza de caché cuenta completo en cada pregunta. No cambia lo que responde.
CUENTA = {"entrada": collections.Counter(), "salida": collections.Counter()}


def instrumenta(responde):
    from mlx_lm.models import qwen3
    if getattr(qwen3.Model, "_contado_vista", False):
        return
    original = qwen3.Model.__call__

    def quien(m):
        if m is responde:
            return "respuesta"
        return "grande" if getattr(getattr(m, "args", None), "num_hidden_layers", 0) >= 36 else "lectura"

    def llamada(self, inputs, *a, **k):
        CUENTA["entrada" if inputs.shape[-1] > 1 else "salida"][quien(self)] += int(inputs.size)
        return original(self, inputs, *a, **k)
    qwen3.Model.__call__ = llamada
    qwen3.Model._contado_vista = True
    from ctxopt.llmparse import ConstrainedLLMParser
    reusa = ConstrainedLLMParser._reuse_prefix

    def reuso(self, ids):
        nuevo = getattr(self, "base_ids", None) is None
        n = reusa(self, ids)
        if n and not nuevo:
            CUENTA["entrada"]["lectura"] += n
        return n
    ConstrainedLLMParser._reuse_prefix = reuso


# Fases en tiempo real: mientras corre una pregunta, OYENTE recibe (tipo, datos) de cada fase y de cada token.
VIVO = {"oyente": None, "grabando": False}


def emite(tipo, datos=None):
    o = VIVO["oyente"]
    if o is not None and VIVO["grabando"]:
        try:
            o(tipo, datos or {})
        except (BrokenPipeError, ConnectionResetError):  # el navegador se fue: la pregunta termina igual
            VIVO["oyente"] = None


def complete_vivo(self, prompt, temperature=0.0, seed=0, max_tokens=80):
    """La misma generación de ctxopt.llm.MLXModel.complete (mismos parámetros y misma salida), avisando cada token."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    mx = self.mx
    ids = self.tok.encode(prompt, add_special_tokens=False)
    mx.random.seed(seed)
    mx.reset_peak_memory()
    sampler = make_sampler(temp=temperature, top_p=1.0)
    text, last, primero = "", None, None
    t0 = time.perf_counter()
    emite("llm_inicio", {"tokens_prompt": len(ids)})
    for r in stream_generate(self.model, self.tok, ids, max_tokens=max_tokens, sampler=sampler,
                             prefill_step_size=self.prefill_step):
        if primero is None:
            primero = time.perf_counter() - t0
            emite("primer_token", {"ms": 1000 * primero})
        text += r.text
        last = r
        emite("token", {"texto": r.text})
    dt = time.perf_counter() - t0
    mx.clear_cache()
    from ctxopt import turboquant as tq
    emite("llm_fin", {"ms": 1000 * dt, "tokens_prompt": len(ids), "tokens_salida": last.generation_tokens if last else 0,
                      "prefill_tps": last.prompt_tps if last else None, "gen_tps": last.generation_tps if last else None,
                      "ram_pico_gb": last.peak_memory if last else None, "kv": tq.memoria(tq.ULTIMA)})
    return {"text": text.split("<|im_end|>")[0], "latency_s": dt, "prompt_tokens": len(ids),
            "completion_tokens": last.generation_tokens if last else 0, "prompt_tps": last.prompt_tps if last else None,
            "peak_mem_gb": last.peak_memory if last else None, "model": self.repo,
            "primer_token_s": primero, "gen_tps": last.generation_tps if last else None}


def envuelve(obj, nombre, fase, extra=None):
    """obj.nombre avisa su inicio y su fin (con milisegundos) mientras se graba una pregunta."""
    original = getattr(obj, nombre)

    def f(*a, **k):
        emite(fase + "_inicio")
        t = time.perf_counter()
        r = original(*a, **k)
        d = {"ms": 1000 * (time.perf_counter() - t)}
        if extra:
            try:
                d.update(extra(r))
            except Exception:                            # noqa: BLE001  el detalle es adorno
                pass
        emite(fase + "_fin", d)
        return r
    setattr(obj, nombre, f)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


class Vista:
    def __init__(self, calentador=True):
        self.estado, self.red, self.S = "cargando", None, None
        self.lock = threading.Lock()
        self.actividad, self.calentado = time.time(), None
        threading.Thread(target=self._cargar, daemon=True).start()
        if calentador:
            threading.Thread(target=self._calentador, daemon=True).start()

    # ------------------------------------------------------------------ calentador
    def _modelos(self):
        """Los modelos MLX del sistema, sin repetir (el 4B del campo y el revisor son el mismo)."""
        S, vistos, out = self.S, set(), []
        cands = [("Qwen3-1.7B responde", getattr(S["modelo"], "model", None))]
        P = S["invernadero"].qwen()
        cands.append(("Qwen3-1.7B con LoRA lee", getattr(P, "model", None)))
        rev = S.get("revisor")
        cands.append(("Qwen3-4B revisa", getattr(getattr(rev, "M", None), "model", None)))
        for nombre, m in cands:
            if m is not None and id(m) not in vistos:
                vistos.add(id(m))
                out.append((nombre, m))
        return out

    def calienta(self):
        """Una pasada de 256 tokens por modelo, del tamaño de un prompt real: toca los pesos y los mismos núcleos que
        usa una pregunta. Después suelta la memoria temporal para no crecer. Devuelve los milisegundos."""
        import mlx.core as mx
        ids = mx.array([list(range(1000, 1256))])
        ms = {}
        for nombre, m in self._modelos():
            t = time.perf_counter()
            mx.eval(m(ids))
            ms[nombre] = round(1000 * (time.perf_counter() - t), 1)
        mx.clear_cache()
        return ms

    def _calentador(self):
        while True:
            time.sleep(5)
            if self.estado != "listo" or time.time() - self.actividad < CALIENTA_CADA:
                continue
            if not self.lock.acquire(blocking=False):  # hay una pregunta corriendo
                continue
            try:
                # en un hilo nuevo, como cada pregunta: MLX no tiene su flujo en un hilo creado antes de cargar
                caja = {}
                h = threading.Thread(target=lambda: caja.update(ms=self.calienta()), daemon=True)
                h.start()
                h.join()
                if "ms" not in caja:
                    raise RuntimeError("el calentador no terminó")
                ms = caja["ms"]
                self.calentado = {"hora": time.strftime("%H:%M:%S"), "ms": ms}
                if sum(ms.values()) > 1500:              # tardó: los pesos estaban en disco
                    log("calentador: modelos de vuelta en memoria", ms)
            except Exception:                            # noqa: BLE001  el calentador nunca tira el servidor
                traceback.print_exc()
            finally:
                self.actividad = time.time()
                self.lock.release()

    # ------------------------------------------------------------------ carga
    def _cargar(self):
        try:
            t0 = time.time()
            from rancho import sistema as rs
            import mlx.core as mx
            mx.set_cache_limit(512 * 2 ** 20)            # MLX no guarda más de 512 MB de memoria temporal libre
            S = rs.sistema()
            instrumenta(S["modelo"].model)
            import types
            from ctxopt import pipeline, turboquant
            turboquant.activar(None)                     # instala el interruptor de la caché KV (empieza normal)
            S["modelo"].complete = types.MethodType(complete_vivo, S["modelo"])
            envuelve(S["enrutador"], "decidir", "ruta", lambda r: {"dominio": r["dominio"], "por": r["por"]})
            dp_extra = lambda r: {"tokens": int(r["tokens"]), "B": r.get("B")}  # noqa: E731
            envuelve(pipeline, "select_stepped", "dp", dp_extra)
            envuelve(S["motor_campo"], "select_stepped", "dp", dp_extra)
            if S.get("revisor") is not None:
                envuelve(S["revisor"], "revisar", "revisor", lambda r: {"acepta": r["acepta"]})
            S["invernadero"].qwen()                     # el analizador con LoRA se carga ahora y no en la primera pregunta
            from app.ajenas import vocabulario
            vocabulario()                                # el vocabulario de las palabras que el rancho conoce, una vez
            # el sistema convierte un error en abstención («no pude leer la pregunta… (RuntimeError)»). Aquí queda la
            # traza en el registro y, si falla el invernadero, se tira la caché de prefijo del analizador con LoRA
            # (se vuelve a calcular igual) y se intenta una vez más.
            for parte in ("invernadero", "campo"):
                obj = S[parte]
                orig = obj.responder

                def con_traza(*a, _orig=orig, _parte=parte, **k):
                    try:
                        return _orig(*a, **k)
                    except Exception:
                        log("error en %s, la traza:" % _parte)
                        traceback.print_exc()
                        if _parte != "invernadero":
                            raise
                    P = S["invernadero"]._qwen
                    if P is not None:
                        P.cache, P.base_ids = P.make_cache(P.model), None
                    mx.clear_cache()
                    r = _orig(*a, **k)
                    log("el invernadero contestó al reintentar con la caché de prefijo nueva")
                    return r
                obj.responder = con_traza
            self.S = S
            self.trI, self.trC = S["invernadero"].tr, S["motor_campo"].arbol
            self.red = self._red()
            # una pregunta completa de ejemplo al cargar: la primera pregunta real ya no paga el arranque
            t1 = time.time()
            try:
                ejs = self.ejemplos()
                for e in (ejs[0], next(x for x in ejs if x["parte"] == "campo")):   # una del invernadero y una del campo
                    rs.responder(e["texto"])
                self.calienta()
            except Exception:                            # noqa: BLE001  calentar es opcional
                traceback.print_exc()
            log("calentado al cargar en %.1f s" % (time.time() - t1))
            self.actividad = time.time()
            self.estado = "listo"
            log("listo en %.1f s: %d nodos en la red" % (time.time() - t0, self.red["n"]))
        except Exception as e:                           # noqa: BLE001
            self.estado = "error: %s" % e
            traceback.print_exc()

    def _red(self):
        """Un solo árbol: Rancho, y debajo el invernadero y el campo, en preorden. Posición radial por hojas."""
        I, C = self.trI, self.trC
        nI, nC = int(I.n), int(C.n)
        self.offI, self.offC = 1, 1 + nI
        N = 1 + nI + nC
        parent = np.empty(N, np.int32)
        parent[0] = -1
        parent[1:1 + nI] = np.where(I.parent >= 0, I.parent + 1, 0)
        parent[1 + nI:] = np.where(C.parent >= 0, C.parent + 1 + nI, 0)
        dom = np.zeros(N, np.uint8)
        dom[1:1 + nI], dom[1 + nI:] = 1, 2
        depth = np.zeros(N, np.uint8)
        depth[1:1 + nI], depth[1 + nI:] = I.depth + 1, C.depth + 1
        size = np.ones(N, np.int64)
        for i in range(N - 1, 0, -1):
            size[parent[i]] += size[i]
        skip = np.arange(N) + size
        anc2 = np.full(N, -1, np.int64)
        for i in range(1, N):
            anc2[i] = i if depth[i] == 2 else anc2[parent[i]]
        L = np.flatnonzero(size == 1)
        gdom, ggrp = 0.05 * len(L), 0.0016 * len(L)
        pos = np.empty(len(L))
        acc, p2, pd = 0.0, None, None
        for k, i in enumerate(L):
            if pd is not None and dom[i] != pd:
                acc += gdom
            elif p2 is not None and anc2[i] != p2:
                acc += ggrp
            pos[k] = acc
            acc += 1
            p2, pd = anc2[i], dom[i]
        acc += gdom
        ang_hoja = 2 * np.pi * pos / acc
        a0 = np.searchsorted(L, np.arange(N))
        a1 = np.searchsorted(L, skip) - 1
        ang = (ang_hoja[a0] + ang_hoja[a1]) / 2
        ang += np.pi - ang[1]                            # invernadero a la izquierda, campo a la derecha
        r = np.asarray(RADIO)[depth]
        x, y = (r * np.cos(ang)).astype(np.float32), (r * np.sin(ang)).astype(np.float32)
        self.parent, self.skip, self.depth = parent, skip, depth
        etiquetas = [[0, "Rancho"], [1, "Invernadero"], [1 + nI, "Campo abierto"]]
        for i in np.flatnonzero(depth == 2):
            etiquetas.append([int(i), self._etiqueta(int(i))])
        return {"n": N, "nI": nI, "nC": nC, "x": b64(x), "y": b64(y), "parent": b64(parent), "dom": b64(dom),
                "depth": b64(depth), "etiquetas": etiquetas}

    def _etiqueta(self, g):
        if g == 0:
            return "Rancho"
        if g == self.offI:
            return "Invernadero AGC 2019"
        if g == self.offC:
            from granja.rancho_ficticio import CORTO
            return "Campo abierto, %s" % CORTO
        tr, i = (self.trI, g - self.offI) if g < self.offC else (self.trC, g - self.offC)
        t = tr.opt_text[int(tr.opt_ptr[i])].lstrip("# ").strip()
        for corte in (" resumen:", " cada 5 min", " por hora", ": "):
            if corte in t and not t.startswith("Compartimento"):
                t = t.split(corte)[0] if corte != ": " else t.split(corte)[0]
                break
        t = t.replace("Compartimento ", "").replace("Variable ", "")
        if int(self.depth[g]) == 2 and " (" in t:
            t = t.split(" (")[0]
        if int(self.depth[g]) == 3:                      # la variable con su nombre en español
            try:
                if tr is self.trI:
                    from ctxopt.data import ALL_VARS
                    t = ALL_VARS[int(tr.var[i])].desc
                else:
                    from granja.catalogo import VARIABLES
                    t = VARIABLES[int(tr.var[i])].desc
            except (IndexError, AttributeError, ImportError):
                pass
        return t[:56]

    # ------------------------------------------------------------------ una pregunta
    def preguntar(self, texto, dominio=None, kv=None, oyente=None):
        if self.estado != "listo":
            return {"error": "todavía cargando (%s)" % self.estado}
        from ctxopt import turboquant as tq
        from rancho import sistema as rs
        kv = kv if kv not in (None, "", "normal") else None
        tq.modo(kv)                                      # valida el modo (k8v4, k8v2, k4v4 o k<b>v<b>)
        with self.lock:
            self.actividad = time.time()
            for c in CUENTA.values():
                c.clear()
            tq.activar(kv)
            tq.ULTIMA[:] = []
            VIVO.update(oyente=oyente, grabando=True)
            try:
                t = time.perf_counter()
                out = rs.responder(texto, None, dominio or None)
                ms = 1000 * (time.perf_counter() - t)
            finally:
                VIVO.update(grabando=False)
                tq.activar(None)
            memoria = tq.memoria(tq.ULTIMA)
            ent, sal = dict(CUENTA["entrada"]), dict(CUENTA["salida"])
            rec = self._recorrido(out, texto)
            tokens = {"entrada": ent, "salida": sal, "total_entrada": sum(ent.values()),
                      "total_salida": sum(sal.values()), "total": sum(ent.values()) + sum(sal.values())}
            d = out.get("detalle") or {}
            res = {"texto": texto, "dominio": out["dominio"], "ruta": out["ruta"], "ms": ms,
                   "respuesta": out["respuesta_final"], "abstencion": out["abstencion"], "lectura": out["lectura"],
                   "contexto": out["contexto"], "calculo": out["calculo"], "campo": out["campo"],
                   "revisor": out["revisor"], "recorrido": rec, "tokens": tokens, "kv": memoria, "kv_modo": kv,
                   "llm": (d.get("respuesta_llm") or {}).get("texto"),
                   "contexto_texto": (d.get("contexto") or {}).get("texto"), "unidad": None, "que": None,
                   "verificacion": None}
            # la descripción y la aclaración usan los mismos analizadores: dentro del candado, como la pregunta
            try:
                res.update(self._describe(out, d))
            except Exception:                            # noqa: BLE001  la descripción es adorno
                traceback.print_exc()
            try:
                res["aclaracion"] = self.aclarar(texto, out)
                if res["aclaracion"] is None and out["dominio"] == "campo" and out["respuesta_final"] is None and \
                        (out.get("abstencion") or "").endswith("(ninguna)"):
                    res["aclaracion"] = self._fuera([])  # el campo no encontró ningún dato en la pregunta
            except Exception:                            # noqa: BLE001  sin aclaración, calla como antes
                traceback.print_exc()
                res["aclaracion"] = None
            self.actividad = time.time()
        return jsonable(res)

    def aclarar(self, texto, out):
        """Si el programa calló porque a la pregunta le falta un dato, una pregunta de vuelta con opciones concretas
        sacadas de los datos. Cada opción trae la pregunta completa y solo se ofrece si el analizador la entiende.
        Si la pregunta habla de algo que el rancho no tiene, no ofrece nada: dice que no sabe y qué datos sí tiene."""
        if out.get("respuesta_final") is not None:
            return None
        from app.ajenas import desconocidas
        if out["dominio"] is None:
            por = (out.get("ruta") or {}).get("por")
            if por == "ambigua":                          # el enrutador vio la pregunta en las dos partes
                return {"pregunta": "¿Es del invernadero o del campo?", "por": "parte",
                        "opciones": [{"etiqueta": "Del invernadero", "texto": texto, "dominio": "invernadero"},
                                     {"etiqueta": "Del campo", "texto": texto, "dominio": "campo"}]}
            if por == "mixta":                            # el sistema ya pide una pregunta por parte
                return None
            return self._fuera(desconocidas(texto))       # no la entendió en ninguna de las dos partes
        aj = desconocidas(texto)
        if aj:                                            # habla de algo que el rancho no tiene: nada de encuestas
            return self._fuera(aj)
        abst = out.get("abstencion") or ""
        if out["dominio"] != "campo" or abst.startswith("la pregunta nombra"):
            return None
        from granja.arbol import CLIMA
        from granja.catalogo import VAR as GV
        M, A, P = self.S["campo"]._sistema()[:3]
        lector = P if P is not None and hasattr(P, "evidencia_texto") else None
        if lector is None:
            return None
        hoy = self.S["enrutador"].decidir(texto, None, None, por_omision=True)["hoy"].get("campo")

        def entiende(t):
            try:
                return A.analizar(t, hoy).marco is not None
            except Exception:                            # noqa: BLE001
                return False

        try:
            ev0 = lector.evidencia_texto(texto, hoy)
        except Exception:                                # noqa: BLE001  fecha ambigua: la pregunta de fecha la hace otro caso
            ev0 = None
        if abst.startswith("no hay datos de eso en la fecha"):
            return self._fecha_cercana(out, M, entiende)
        if ev0 is not None and not ev0.get("variables") and len(ev0.get("lotes") or []) == 1 and not ev0.get("codigos") \
                and not ev0.get("pide_lote"):
            return self._que_dato(ev0, M, entiende)
        if not (abst.startswith("no entendí la pregunta") or abst.startswith("no estoy seguro")):
            return None
        if abst.startswith("no estoy seguro"):
            # el revisor calló una lectura adivinada: lo que les falta a las reglas es lo que hay que preguntar
            lr = A.analizar(texto, hoy)
            if lr.marco is not None or not lr.por_que:
                return None
            razon = lr.por_que
        else:
            razon = abst.split(": ", 1)[-1]
        ev = lector.evidencia_texto(texto, hoy)
        vars_, lotes = list(ev.get("variables") or []), list(ev.get("lotes") or [])
        if len(vars_) != 1 or vars_[0] not in GV:
            return None
        v = GV[vars_[0]]
        arbol = M.arbol

        import re
        import unicodedata
        llano = unicodedata.normalize("NFD", texto.lower()).encode("ascii", "ignore").decode()
        from granja.analizador import EST_MAX, EST_MIN, MEDIA, SUMA
        con_estadistica = any(re.search(x, llano) for x in (MEDIA, EST_MAX, EST_MIN, SUMA))
        intensiva = getattr(v, "clase", "") == "intensiva"
        prom = ", en promedio" if intensiva and not con_estadistica else ""
        ciclo_ini, ciclo_fin = CICLO

        def lotes_con(var):
            from granja.rancho_ficticio import CENTRALES as centrales
            return [x for x in centrales if len(arbol.hojas(x, var))] or [
                e for e in arbol.ents[1:] if len(arbol.hojas(e, var))][:4]

        if (razon.startswith("sin ventana") and v.grupo != "clima" and len(lotes) != 1) or \
                (razon.startswith("sin lote") and v.grupo != "clima"):
            ops = [{"etiqueta": "Lote %s" % x, "texto": inserta(texto, "del lote %s" % x)} for x in lotes_con(v.name)]
            ops = [o for o in ops if entiende(o["texto"]) or razon.startswith("sin ventana")]
            from granja.rancho_ficticio import CENTRALES as cen
            return {"pregunta": "¿De qué lote quieres %s? Los cuatro con estaciones de campo son %s y %s." % (
                        v.nombre, ", ".join(cen[:-1]), cen[-1]),
                    "por": "lote", "opciones": ops, "libre": "o escribe el lote, por ejemplo «del lote E3»"} if ops else None
        if razon.startswith("sin ventana"):
            ent = CLIMA if v.grupo == "clima" else lotes[0]
            S = arbol.day_str
            dias = sorted({int(arbol.d0[h]) for h in arbol.hojas(ent, v.name)})
            if not dias:
                return None
            ultimo = S[dias[-1]]
            en_ciclo = [k for k in dias if ciclo_ini <= S[k] <= ciclo_fin] or dias
            meses = {}
            for k in en_ciclo:
                meses[S[k][:7]] = meses.get(S[k][:7], 0) + 1
            recientes = [m for m in sorted(meses) if meses[m] >= 2][-3:]
            ops = [{"etiqueta": "%s: %s" % (QUE_ES.get(v.freq, "el último dato").capitalize(), fecha_es(ultimo)),
                    "texto": inserta(texto, "el " + fecha_es(ultimo))}]
            for m in recientes:
                nom = "%s de %s" % (MESES_ES[int(m[5:]) - 1], m[:4])
                ops.append({"etiqueta": nom.capitalize() + (" (promedio)" if prom else ""), "texto": inserta(texto, "en " + nom + prom)})
            ops.append({"etiqueta": "Todo el ciclo 2026" + (" (promedio)" if prom else ""),
                        "texto": inserta(texto, "del %s al %s%s" % (fecha_es(ciclo_ini), fecha_es(ciclo_fin), prom))})
            ops = [o for o in ops if entiende(o["texto"])]
            donde = "" if ent == CLIMA else " de %s" % ent
            return {"pregunta": "¿De qué fecha o periodo quieres %s%s? El ciclo del maíz fue del %s al %s, y el último "
                                "dato es del %s." % (v.nombre, donde, fecha_es(ciclo_ini, False), fecha_es(ciclo_fin),
                                                     fecha_es(ultimo)),
                    "por": "fecha", "opciones": ops, "libre": "o escribe la fecha, por ejemplo «en agosto de 2026»"} if ops else None
        if razon.startswith("falta la estad"):
            ops = [{"etiqueta": e, "texto": inserta(texto, f)} for e, f in
                   (("El promedio", ", en promedio"), ("El máximo", ", el máximo"), ("El mínimo", ", el mínimo"))]
            ops = [o for o in ops if entiende(o["texto"])]
            de = "del " + v.nombre[3:] if v.nombre.startswith("el ") else "de " + v.nombre
            return {"pregunta": "¿Qué quieres %s en ese periodo?" % de, "por": "estadística", "opciones": ops,
                    "libre": None} if ops else None
        return None

    def _fecha_cercana(self, out, M, entiende):
        """El lote no tiene el dato en la fecha que se pidió (un día sin escena, por ejemplo). Ofrece el dato anterior y
        el siguiente más cercanos, cada uno con la pregunta completa."""
        from granja.catalogo import VAR as GV
        ps = ((out.get("detalle") or {}).get("marco") or {}).get("partes") or []
        if len(ps) != 1 or ps[0].get("var") not in GV:
            return None
        p, arbol = ps[0], M.arbol
        v, S = GV[p["var"]], arbol.day_str
        dias = sorted({int(arbol.d0[h]) for h in arbol.hojas(p["ent"], p["var"])})
        antes = [k for k in dias if k < int(p["d0"])][-1:]
        despues = [k for k in dias if k > int(p["d1"])][:1]
        donde = "en el campo" if p["ent"] == "clima" else "del lote %s" % p["ent"]
        ops = []
        for k, cual in [(x, "el dato anterior") for x in antes] + [(x, "el dato siguiente") for x in despues]:
            t = "¿Cuál fue %s %s el %s?" % (v.nombre, donde, fecha_es(S[k]))
            if entiende(t):
                ops.append({"etiqueta": "%s, %s" % (fecha_es(S[k]).capitalize(), cual), "texto": t})
        if not ops:
            return None
        de = "del " + v.nombre[3:] if v.nombre.startswith("el ") else "de " + v.nombre
        return {"pregunta": "Ese día no hay dato %s %s. ¿Quieres el más cercano?" % (de, donde),
                "por": "fecha", "opciones": ops, "libre": None}

    @staticmethod
    def _fuera(aj):
        """La pregunta habla de algo que el rancho no tiene: lo dice, nombra las palabras que no reconoce y cuenta qué
        datos sí tiene. Sin opciones, para no llevar a un dato del rancho que no tiene que ver."""
        q = ["«%s»" % w for w in aj[:3]]
        no = ("No reconozco %s. " % (q[0] if len(q) == 1 else ", ".join(q[:-1]) + " ni " + q[-1])) if q else ""
        return {"pregunta": "No sé contestar eso con los datos del rancho", "por": "fuera", "opciones": [],
                "desconocidas": aj,
                "nota": no + "Del campo tengo satélite, radar, clima, riegos y visitas de campo de 2026. Del invernadero "
                             "tengo clima, consumos, cosecha y costos del concurso de 2019 a 2020."}

    # lo que se ofrece cuando la pregunta no dice qué dato quiere, en este orden y solo si hay datos en el periodo
    QUE_DATO = [("ndvi", "Vigor del cultivo (NDVI)"), ("ndmi", "Humedad de la planta (NDMI)"), ("riego_mm", "Riego"),
                ("altura_cm", "Altura de planta"), ("etapa", "Etapa del cultivo"), ("lluvia", "Lluvia en el campo"),
                ("estres", "Estrés hídrico visible"), ("vv_db", "Radar (VV)")]
    CUANTOS = {"escena": ("imagen de satélite", "imágenes de satélite"), "pasada": ("pasada de radar", "pasadas de radar"),
               "día": ("día con dato", "días con dato"), "captura": ("visita de campo", "visitas de campo")}

    def _que_dato(self, ev, M, entiende):
        """«¿Cómo le fue a F4 en abril?» nombra el lote y la fecha pero no el dato. Se pregunta cuál, con hasta cuatro
        opciones de lo que sí hay de ese lote en ese periodo. Cada opción trae la pregunta completa y, si hay fecha,
        solo se ofrece si el analizador de reglas la entiende."""
        from granja.arbol import CLIMA
        from granja.catalogo import VAR as GV
        arbol = M.arbol
        S = arbol.day_str
        lote, win = ev["lotes"][0], ev.get("ventana")
        if win is not None:
            d0, d1 = int(win[0]), int(win[1])
            a, b = S[d0], S[d1]
            periodo = " en %s de %s" % (MESES_ES[int(a[5:7]) - 1], a[:4]) if a[:7] == b[:7] else \
                " del %s al %s" % (fecha_es(a), fecha_es(b))
        else:
            d0, d1, periodo = 0, len(S) - 1, ""
        ops = []
        for nombre, etiqueta in self.QUE_DATO:
            v = GV.get(nombre)
            if v is None:
                continue
            ent = CLIMA if v.grupo == "clima" else lote
            dias = sorted({int(arbol.d0[h]) for h in arbol.hojas(ent, nombre) if d0 <= int(arbol.d0[h]) <= d1})
            if not dias:
                continue
            donde = "en el campo" if ent == CLIMA else "del lote %s" % lote
            n, (uno, varios) = len(dias), (("riego medido", "riegos medidos") if nombre == "riego_mm" else
                                           self.CUANTOS.get(v.freq, ("dato", "datos")))
            ultimo = fecha_es(S[dias[-1]])
            if v.tipo != "num":
                cands = ["¿Cuál fue %s %s el %s?" % (v.nombre, donde, ultimo)]
                detalle = "Lo que se vio en la última %s, el %s" % (uno, fecha_es(S[dias[-1]], False))
            elif v.clase == "aditiva":
                cands = ["¿Cuál fue %s total %s%s?" % (v.nombre, donde, periodo),
                         "¿Cuánta lluvia cayó en el campo%s?" % periodo if nombre == "lluvia" else
                         "¿Cuánto riego recibió el lote %s%s?" % (lote, periodo)]
                detalle = "Total de %d %s" % (n, uno if n == 1 else varios)
            else:
                cands = ["¿Cuál fue %s %s%s, en promedio?" % (v.nombre, donde, periodo),
                         "¿Cuál fue %s promedio %s%s?" % (v.nombre, donde, periodo)]
                detalle = ("Promedio de %d %s" % (n, varios)) if n > 1 else \
                    "Una sola %s, del %s" % (uno, fecha_es(S[dias[0]], False))
            texto = next((c for c in cands if entiende(c)), None) if win is not None else cands[0]
            if texto is None:
                continue
            ops.append({"etiqueta": etiqueta, "detalle": detalle, "texto": texto})
            if len(ops) == 4:
                break
        if not ops:
            return None
        return {"pregunta": "¿Qué quieres saber de %s%s?" % (lote, periodo), "por": "dato",
                "nota": "Estos son los datos que hay de %s%s." % (lote, " en ese periodo" if periodo else ""),
                "opciones": ops, "libre": "o escribe qué dato quieres, por ejemplo «el NDRE»",
                "plantilla": "¿Cuál fue {} del lote %s%s?" % (lote, periodo)}

    def _describe(self, out, d):
        """Qué se preguntó en palabras y la unidad de la respuesta."""
        if out["dominio"] == "invernadero" and d.get("marco"):
            from ctxopt import semantic
            from ctxopt.data import VAR
            op, parts = semantic.parse_frame_key(d["marco"], self.S["invernadero"].S)
            p = parts[0]
            v = VAR.get(p.var)
            comps = sorted({x.comp for x in parts})
            donde = p.comp if len(comps) == 1 else "%d compartimentos" % len(comps)
            unidad = getattr(v, "unit", None) if v else None
            if unidad and p.kind in ("period_sum", "week_sum"):
                unidad = unidad.replace(" por día", "")
            return {"que": "%s, %s" % (v.desc if v else p.var, donde), "unidad": unidad}
        if out["dominio"] == "campo" and d.get("marco"):
            from granja.catalogo import VAR as GV
            ps = d["marco"]["partes"]
            p = ps[0]
            v = GV.get(p.get("var"))
            ver = d.get("verificacion") or {}
            ents = sorted({x.get("ent") for x in ps})
            donde = p.get("ent") if len(ents) == 1 else "%d lotes" % len(ents)
            cuenta = "cuent" in str(p.get("kind")) or "cuant" in str(p.get("kind"))      # un conteo no lleva unidad
            return {"que": "%s, %s" % (v.desc if v else p.get("var"), donde), "unidad": None if cuenta or not v else v.unit,
                    "verificacion": {"estado": ver.get("estado"), "frase": ver.get("frase")}}
        return {}

    def _recorrido(self, out, texto):
        dom = out["dominio"]
        rec = {"dominio": dom, "camino": [0], "candidatos": [], "n_candidatos": 0, "elegidos": [], "precomputo": [],
               "podados": [], "etiquetas": {}}
        if dom is None:
            return rec
        d = out.get("detalle") or {}
        try:
            if dom == "invernadero":
                nodos, calcs, cerr, cand = self._sel_invernadero(d, texto)
                off = self.offI
            else:
                nodos, calcs, cerr, cand = self._sel_campo(d, texto)
                off = self.offC
        except Exception:                                # noqa: BLE001  sin marco no hay selección que mostrar
            traceback.print_exc()
            nodos, calcs, cerr, cand, off = [], [], [], [], (self.offI if dom == "invernadero" else self.offC)
        g = lambda xs: sorted({int(x) + off for x in xs})  # noqa: E731
        el, pc, ce, ca = g(nodos), g(calcs), g(cerr), g(cand)
        # el precómputo se dibuja donde poda (su nodo ancla). La copia del resultado en la raíz no poda nada.
        pc = [i for i in pc if int(self.depth[i]) >= 3] or ([i for i in ce] if ce else [])
        camino = {0, off}
        for i in el + pc:
            j = i
            while j > 0 and j not in camino:
                camino.add(j)
                j = int(self.parent[j])
        rec.update(camino=sorted(camino, key=lambda i: (int(self.depth[i]), i)), elegidos=el, precomputo=pc,
                   podados=[[i, int(self.skip[i])] for i in ce], n_candidatos=len(ca),
                   candidatos=ca if len(ca) <= 6000 else ca[:: max(1, len(ca) // 6000)])
        rec["etiquetas"] = {str(i): self._etiqueta(i) for i in rec["camino"][:60] + el[:30] + pc}
        return rec

    def _sel_invernadero(self, d, texto):
        if not d.get("marco"):
            return [], [], [], []
        from ctxopt import pipeline, queries, semantic
        inv = self.S["invernadero"]
        op, parts = semantic.parse_frame_key(d["marco"], inv.S)
        q = queries.Query("rancho", "rancho", texto, parts, "num", None, op=op, family="rancho")
        tool = (inv.ex, inv.tc)
        u, ext, calc, calc_text, calc_node, calc_cost = pipeline.tool_utility(inv.tr, q, tool, op)
        cand = np.unique(inv.tr.opt_node[np.flatnonzero(u > 0)]) if len(u) else []
        sel = pipeline.select_stepped(inv.tr, q, tool, op)
        opts = sel["opts"]
        nodos = [int(inv.tr.opt_node[o]) for o in opts if o >= 0 and inv.tr.opt_node[o] != 0]
        # el cálculo se puede mandar como una línea en la raíz, pero sale del nodo ancla de cada parte (su semana o su
        # variable): ahí se dibuja el precómputo y su subárbol es lo que ya no hace falta mandar
        from ctxopt import tools
        anclas = []
        for p in parts:
            try:
                anclas.append(tools.anchor_node(inv.tr, p))
            except (ValueError, IndexError, KeyError):
                pass
        usa_calculo = any(o < 0 for o in opts)
        calcs = sorted(set(anclas)) if usa_calculo else []
        cerr = calcs
        return nodos, calcs, cerr, list(cand) + calcs

    def _sel_campo(self, d, texto):
        m = d.get("marco")
        if not m:
            return [], [], [], []
        from granja import marco, seleccion
        M, A = self.S["campo"]._sistema()[:2]
        op, parts = marco.desde_clave(m["clave"], A.S)
        q = marco.pregunta(op, parts, texto, fichas=A.fichas)
        sel = M.select_stepped(q)
        u = seleccion.utilidad_herramienta(M.arbol, q, M.tool)[0]
        cand = np.unique(M.arbol.opt_node[np.flatnonzero(u > 0)]) if len(u) else []
        calc = [n for n, o in zip(sel.get("opt_nodes", []), sel["opts"]) if o < 0]
        nodos = [n for n, o in zip(sel.get("opt_nodes", []), sel["opts"]) if o >= 0]
        return nodos, calc, sel.get("closed_nodes", []), list(cand) + calc

    def ejemplos(self):
        return [
            {"texto": "¿Cuánto costó la calefacción en el compartimento Automatoes durante la semana del 2020-04-06 "
                      "al 2020-04-12? Responde en €/m2.", "parte": "invernadero"},
            {"texto": "¿Qué compartimento tuvo el menor costo de calefacción durante el mes de enero de 2020?",
             "parte": "invernadero"},
            {"texto": "¿Cuál fue el NDVI promedio del lote C3 en julio de 2026?", "parte": "campo"},
            {"texto": "¿Cuánta lluvia cayó en el campo en agosto de 2026?", "parte": "campo"},
            {"texto": "¿Qué lote tuvo el NDVI más alto el 11 de agosto de 2026?", "parte": "campo"},
            {"texto": "¿Cuál es el precio del maíz en Chicago?", "parte": "ajena"},
        ]


from granja.rancho_ficticio import CICLO           # ciclo del maíz del rancho ficticio: siembra en mayo, corte en octubre
MESES_ES = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
QUE_ES = {"escena": "la última imagen de satélite", "pasada": "la última pasada de radar", "día": "el último día con dato",
          "captura": "la última visita de campo"}


def fecha_es(iso, anio=True):
    y, m, d = iso[:10].split("-")
    return "%d de %s%s" % (int(d), MESES_ES[int(m) - 1], " de %s" % y if anio else "")


def inserta(texto, frase):
    """La pregunta con lo que faltaba: «¿Cuál fue el NDVI de F4?» + «en julio de 2026»."""
    t, fin = texto.strip(), ""
    while t and t[-1] in "?¿. ":
        fin = "?" if t[-1] == "?" else fin
        t = t[:-1]
    return "%s%s%s%s" % (t, "" if frase.startswith(",") else " ", frase, fin or "?")


VISTA = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, tipo="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/estado":
            return self._send(200, {"estado": VISTA.estado, "ejemplos": VISTA.ejemplos(), "calentado": VISTA.calentado})
        if path == "/api/red":
            if VISTA.red is None:
                return self._send(503, {"estado": VISTA.estado})
            return self._send(200, VISTA.red)
        for pre, base in RUTAS.items():
            if path.startswith(pre):
                return self._archivo(base, path[len(pre):])
        if path in ("/vivo", "/vivo/"):
            return self._archivo(STATIC, "vivo.html")
        return self._archivo(STATIC, "nuestro.html" if path in ("/", "") else path.lstrip("/"))

    def _vivo(self, body):
        """La pregunta en tiempo real: eventos del servidor (text/event-stream) con cada fase y cada token."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        t0 = time.perf_counter()

        def enviar(tipo, datos):
            d = dict(jsonable(datos) or {}, tipo=tipo, t=1000 * (time.perf_counter() - t0))
            self.wfile.write(("data: " + json.dumps(d, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()
        try:
            enviar("inicio", {})
            res = VISTA.preguntar(body.get("texto", "").strip(), body.get("dominio"), body.get("kv"), oyente=enviar)
            res.pop("recorrido", None)
            enviar("fin", res)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _archivo(self, base, rel):
        f = os.path.realpath(os.path.join(base, rel))
        if not f.startswith(os.path.realpath(base)) or not os.path.isfile(f):
            return self._send(404, {"error": "no existe"})
        with open(f, "rb") as h:
            return self._send(200, h.read(), TIPOS.get(os.path.splitext(f)[1], "application/octet-stream"))

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/preguntar":
                return self._send(200, VISTA.preguntar(body.get("texto", "").strip(), body.get("dominio"), body.get("kv")))
            if self.path == "/api/vivo":
                return self._vivo(body)
            return self._send(404, {"error": "no existe"})
        except Exception as e:                           # noqa: BLE001
            traceback.print_exc()
            return self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    global VISTA
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--sin-calentador", action="store_true", help="no mantener los modelos en memoria entre preguntas")
    a = ap.parse_args()
    VISTA = Vista(calentador=not a.sin_calentador)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    log("abre http://localhost:%d" % a.port)
    srv.serve_forever()


if __name__ == "__main__":
    main()
