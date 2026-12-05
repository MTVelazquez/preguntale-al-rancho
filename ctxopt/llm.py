# -*- coding: utf-8 -*-
"""
Cliente del LLM local.

Dos backends con la misma interfaz complete(prompt, ...):
  MLX       modelo ligero en el mismo proceso (Qwen3-1.7B 4 bits, mlx-lm), prellenado
            por bloques de 512 tokens; es el que usan los experimentos.
  LM Studio API compatible con OpenAI en localhost:1234 (se usa solo para embeddings).

La plantilla de chat se escribe a mano (el prompt exacto queda registrado) y los
parametros de muestreo son fijos. Las respuestas se guardan en un JSONL para poder
reanudar y auditar.
"""
import hashlib
import json
import os
import re
import time
import urllib.request

import numpy as np

from .data import COMPARTMENTS

URL = os.environ.get("LMSTUDIO_URL", "http://localhost:1234")
SYSTEM = ("Eres un asistente agronómico para invernaderos de alta tecnología. Responde la pregunta usando "
          "únicamente los datos del contexto. Si el dato necesario no está en el contexto, responde null. "
          "Responde solo con un objeto JSON en una línea, sin explicación.")


SYSTEM_TOOL = SYSTEM + " Las líneas que empiezan con 'Cálculo' ya traen el resultado exacto: úsalas."


def build_prompt(context, q, no_think=True, today=None, tool=False):
    """Plantilla ChatML de Qwen3. no_think cierra el bloque de razonamiento vacio
    (modo sin pensamiento de los modelos hibridos Qwen3). today agrega la fecha de la
    consulta (preguntas con fechas relativas); tool usa el mensaje de sistema que menciona
    las lineas de calculo (opcion de herramienta)."""
    user = "Contexto:\n%s\n\n%sPregunta: %s\nFormato de respuesta: %s" % (
        context, "Fecha de hoy: %s\n" % today if today else "", q.text, q.fmt)
    return ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s"
            % (SYSTEM_TOOL if tool else SYSTEM, user, "<think>\n\n</think>\n\n" if no_think else ""))


MLX_REPO = os.environ.get("MLX_MODEL", "mlx-community/Qwen3-1.7B-4bit")


class MLXModel:
    """Modelo ligero en proceso con mlx-lm. Muestreo: temperatura T, top_p = 1."""

    def __init__(self, repo=MLX_REPO, prefill_step=512, adapter_path=None):
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_lm import load
        self.mx = mx
        self.path = snapshot_download(repo)
        self.repo = repo + ("+lora" if adapter_path else "")
        self.model, self.tok = load(self.path, adapter_path=adapter_path)
        self.prefill_step = prefill_step

    def complete(self, prompt, temperature=0.0, seed=0, max_tokens=80):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        mx = self.mx
        ids = self.tok.encode(prompt, add_special_tokens=False)
        mx.random.seed(seed)
        mx.reset_peak_memory()
        sampler = make_sampler(temp=temperature, top_p=1.0)
        text, last = "", None
        t0 = time.perf_counter()
        for r in stream_generate(self.model, self.tok, ids, max_tokens=max_tokens, sampler=sampler,
                                 prefill_step_size=self.prefill_step):
            text += r.text
            last = r
        dt = time.perf_counter() - t0
        mx.clear_cache()
        return {"text": text.split("<|im_end|>")[0], "latency_s": dt,
                "prompt_tokens": len(ids), "completion_tokens": last.generation_tokens if last else 0,
                "prompt_tps": last.prompt_tps if last else None,
                "peak_mem_gb": last.peak_memory if last else None, "model": self.repo}


def _post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def complete(prompt, model, temperature=0.0, seed=0, max_tokens=80):
    body = {"model": model, "prompt": prompt, "temperature": temperature, "top_p": 1.0,
            "max_tokens": max_tokens, "seed": seed, "stop": ["<|im_end|>"]}
    t0 = time.perf_counter()
    r = _post("/v1/completions", body)
    dt = time.perf_counter() - t0
    u = r.get("usage", {})
    return {"text": r["choices"][0]["text"], "latency_s": dt,
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "model": r.get("model", model)}


def embed(texts, model="nomic", batch=64, verbose=False):
    out = []
    for i in range(0, len(texts), batch):
        r = _post("/v1/embeddings", {"model": model, "input": texts[i:i + batch]})
        out.extend(d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"]))
        if verbose and (i // batch) % 100 == 0:
            print("  embeddings %d/%d" % (i + len(texts[i:i + batch]), len(texts)), flush=True)
    return np.asarray(out, dtype=np.float32)


# ----------------------------------------------------------------------
# lectura de la respuesta
# ----------------------------------------------------------------------
def _num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group(0).replace(",", ".")) if m else None


def parse_answer(text, kind, keys=None):
    obj = None
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if kind == "multi":
        if not isinstance(obj, dict):
            return None
        keys = keys or ["Tair", "Rhair", "CO2air"]
        low = {str(k).lower(): v for k, v in obj.items()}     # "RHair" cuenta como "Rhair"
        return {k: _num(low.get(k.lower())) for k in keys if _num(low.get(k.lower())) is not None}
    raw = obj.get("respuesta") if isinstance(obj, dict) else text
    if raw is None:
        return None
    s = str(raw)
    if kind == "num":
        return _num(raw)
    if kind == "time":
        m = re.search(r"(\d{1,2}):(\d\d)", s)
        return "%02d:%s" % (int(m.group(1)), m.group(2)) if m else None
    if kind == "date":
        m = re.search(r"\d{4}-\d\d-\d\d", s)
        return m.group(0) if m else None
    if kind == "comp":
        hits = [c for c in COMPARTMENTS if c.lower() in s.lower()]
        return hits[0] if len(hits) == 1 else None
    raise ValueError(kind)


def canon(pred):
    """Forma canonica de una respuesta para medir acuerdo entre ejecuciones."""
    if pred is None:
        return "null"
    if isinstance(pred, dict):
        return json.dumps({k: round(v, 4) for k, v in sorted(pred.items())})
    if isinstance(pred, float):
        return "%.6g" % pred
    return str(pred)


def prompt_hash(prompt):
    return hashlib.sha1(prompt.encode()).hexdigest()[:16]
