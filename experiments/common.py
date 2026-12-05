# -*- coding: utf-8 -*-
"""Carga compartida para los scripts de experimentos."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ctxopt import data, llm, queries, tokens  # noqa: E402
from ctxopt import tree as T  # noqa: E402
from ctxopt.baselines import RAG  # noqa: E402

DATA = os.environ.get("AGC_DIR", os.path.join(ROOT, "data", "agc2019"))
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(RESULTS, "cache")


def load_all(with_rag=True, verbose=True):
    ds = data.load(DATA)
    tc = tokens.TokenCounter()
    tr = T.TelemetryTree(ds, tc, cache_dir=CACHE, verbose=verbose)
    qs = queries.generate(ds)
    rag = None
    if with_rag:
        rag = RAG(tr, llm.embed, cache_path=os.path.join(CACHE, "rag_nomic_%d.npz" % tr.N), verbose=verbose)
    return ds, tc, tr, qs, rag


if __name__ == "__main__":
    # construir (o verificar) el indice de RAG
    import time
    t0 = time.time()
    ds, tc, tr, qs, rag = load_all()
    print("indice listo: %d fragmentos, %.0f s" % (len(rag.ids), time.time() - t0))
