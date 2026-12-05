#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests_turboquant.py  Pruebas de ctxopt/turboquant.py: el cuantizador contra el paper, el empaquetado de bits, la caché
KV de mlx_lm (forma, error, sumidero, recorte y memoria) y el interruptor. No carga ningún modelo de lenguaje.
Uso:  .venv/bin/python tests/tests_turboquant.py     (o  python3 -m pytest -q tests/tests_turboquant.py)
"""
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ctxopt import turboquant as tq  # noqa: E402

D = 128


def _vectores(forma, semilla=0, escala=3.0):
    import mlx.core as mx
    x = np.random.default_rng(semilla).standard_normal(forma).astype(np.float32) * escala
    return x, mx.array(x)


def test_rotacion_ortogonal():
    R = tq.rotacion(D)
    assert np.allclose(R @ R.T, np.eye(D), atol=1e-5)


def test_mse_como_el_paper():
    """D_mse de un vector unitario (Teorema 1 del paper): 0.117, 0.03 y 0.009 para 2, 3 y 4 bits."""
    for b, tol in ((2, 0.01), (3, 0.006), (4, 0.002)):
        assert abs(D * tq.libro(D, b)[2] - tq.D_MSE_PAPER[b]) < tol, (b, D * tq.libro(D, b)[2])


def test_empaquetado_exacto():
    import mlx.core as mx
    x, X = _vectores((2, 4, 300, D))
    for b in tq.BITS_VALIDOS:
        Q = tq.cuantizador(D, b)
        pal, n = Q.cuantiza(X)
        assert pal.shape[-1] == tq.palabras(D, b)
        cod = mx.bitwise_and(mx.right_shift(pal[..., None], Q.corrimientos), Q.mascara).reshape(
            pal.shape[:-1] + (Q.W * Q.k,))[..., :D]
        y = np.array(X / mx.sqrt(mx.sum(X * X, axis=-1, keepdims=True)) @ Q.R)
        directo = np.searchsorted(np.array(Q.fronteras), y)              # celda por búsqueda en NumPy
        assert np.mean(np.array(cod) == directo) > 0.9999, b


def test_reconstruccion_con_el_error_esperado():
    x, X = _vectores((1, 8, 2000, D), semilla=1)
    for b in (2, 4, 8):
        Q = tq.cuantizador(D, b)
        xr = np.array(Q.reconstruye(*Q.cuantiza(X)))
        rel = np.mean(np.sum((x - xr) ** 2, -1) / np.sum(x * x, -1))
        esperado = D * tq.libro(D, b)[2]
        assert abs(rel - esperado) < 0.1 * esperado + 2e-4, (b, rel, esperado)


def test_cache_forma_sumidero_y_recorte():
    import mlx.core as mx
    c = tq.TurboQuantKVCache(4, 8, 1)
    _, k1 = _vectores((1, 8, 50, D), 2)
    _, v1 = _vectores((1, 8, 50, D), 3)
    K, V = c.update_and_fetch(k1.astype(mx.float16), v1.astype(mx.float16))
    assert K.shape == (1, 8, 50, D) and V.shape == (1, 8, 50, D) and c.offset == 50
    assert np.allclose(np.array(K[..., :1, :]), np.array(k1[..., :1, :].astype(mx.float16)), atol=1e-2)   # sumidero completo
    _, k2 = _vectores((1, 8, 1, D), 4)
    K, V = c.update_and_fetch(k2.astype(mx.float16), k2.astype(mx.float16))
    assert K.shape[2] == 51 and c.offset == 51
    c.trim(10)
    assert c.offset == 41 and c.is_trimmable()


def test_memoria_de_la_cache():
    import mlx.core as mx
    caches = [tq.TurboQuantKVCache(4, 8, 1) for _ in range(3)]
    _, k = _vectores((1, 8, 100, D), 5)
    for c in caches:
        c.update_and_fetch(k.astype(mx.float16), k.astype(mx.float16))
    m = tq.memoria(caches)
    normal = 3 * 8 * 100 * D * 2 * 2
    assert m["normal_bytes"] == normal and m["modo"] == "turboquant"
    esperado = 3 * 8 * (100 * tq.bytes_kv(D, 8, 4) + 1 * D * 2 * 2)
    assert m["en_uso_bytes"] == esperado == m["modos"]["k8v4"], (m["en_uso_bytes"], esperado)
    assert 2.5 < normal / m["en_uso_bytes"] < 2.7


def test_modos_e_interruptor():
    assert tq.modo("") is None and tq.modo(None) is None
    assert tq.modo("k8v4")["bits_v"] == 4 and tq.modo("k16v2")["bits_k"] == 16
    for malo in ("k7v4", "v4", "k8v1"):
        try:
            tq.modo(malo)
        except ValueError:
            continue
        raise AssertionError(malo)
    import importlib
    G = importlib.import_module("mlx_lm.generate")
    tq.activar("k8v4")

    class Falso:
        layers = [0, 0]
    c = G.make_prompt_cache(Falso())
    assert len(c) == 2 and hasattr(c[0], "tq_bits") and c[0].bits_k == 8 and not hasattr(c[0], "bits")
    tq.activar(None)
    c = G.make_prompt_cache(Falso())
    assert not hasattr(c[0], "tq_bits")


def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            status = "ok"
        except Exception:
            status, fails = "FALLA", fails + 1
            traceback.print_exc()
        print("%-6s %-45s %6.2f s" % (status, name, time.time() - t0), flush=True)
    print("%d pruebas, %d fallas, %.1f s" % (len(tests), fails, time.time() - t_all))
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
