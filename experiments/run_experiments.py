#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiments.py  Experimentos del Midterm 1 (M1-M2) y vista previa de M3.

Etapas (--stages, separadas por coma):
  select    barrido de presupuestos: tokens, tiempo, utilidad y suficiencia (lector exacto)
            de full, uniform, rag, greedy y dp en las 60 preguntas; determinismo y memoria.
  scaling   tiempo y memoria de la DP contra N*B en el arbol completo.
  adaptive  presupuesto minimo para alcanzar theta * U*(B) usando la curva de la DP (M3).
  checks    aditividad de los costos en tokens (supuesto S2).
  llm       LLM ligero local (Qwen3-1.7B 4 bits, MLX): exactitud, completitud y acuerdo
            entre 5 ejecuciones.
  semantic  conjunto principal (5 familias economicas) y validacion semantica: exactitud del
            analizador (reglas y Qwen3-1.7B), invariancia del contexto de la DP entre
            paraFrasis, discriminacion en pares contrastivos y caida de exactitud del LLM.
            No entra en las etapas por omision; correr con --stages semantic.
  system    sistema completo: analizador (reglas o Qwen3-1.7B restringido) -> DP sin o con opcion de
            herramienta -> Qwen3-1.7B responde. Conjunto de diseno (--set design) o retenido
            (--set holdout: otras semillas y parafrasis nuevas; --set holdout2: segundo retenido,
            semillas 4039 y 4038, escrito despues de ver el primero; --set holdout3: tercero, semillas 6039 y
            6038, escrito despues de ver el segundo); economico y de estres.
            Antes de un retenido se verifica su SHA1SUMS.
Salidas: results/results.json, results/selection.csv, results/llm_runs.jsonl,
         results/semantic_runs.jsonl, results/semantic_items.csv
Uso:  python3 experiments/run_experiments.py [--quick] [--stages select,scaling,adaptive,llm]
      python3 experiments/run_experiments.py --stages semantic [--no-llm]
"""
import argparse
import collections
import csv
import json
import os
import platform
import time

import numpy as np

from common import CACHE, DATA, RESULTS, ROOT, load_all  # noqa: F401

import hashlib

from ctxopt import data, knapsack, llm, llmparse, nlparse, pipeline, queries, semantic, tools
from ctxopt import tree as ctree
from ctxopt.reader import Reader
from ctxopt.utility import utility

BUDGETS = [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
B_MAIN = 2048
CTX_MAX = 30000          # tokens maximos de prompt (Qwen3-1.7B admite 32768)
THETAS = [0.5, 0.8, 0.9, 0.95, 0.99, 1.0]


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=conv)


def load_results():
    p = os.path.join(RESULTS, "results.json")
    return json.load(open(p, encoding="utf8")) if os.path.exists(p) else {}


# ----------------------------------------------------------------------
def stage_select(tr, qs, rag, quick):
    rd = Reader(tr.day_str)
    budgets = [256, 512, 1024, 2048] if quick else BUDGETS
    qvecs = llm.embed(["search_query: " + q.text for q in qs])
    rows = []
    for qi, q in enumerate(qs):
        conds = [("full", None), ("uniform", None)] + [(m, B) for B in budgets for m in ("rag", "greedy", "dp")]
        for m, B in conds:
            r = pipeline.select(m, tr, q, B or 0, rag=rag, qvec=qvecs[qi])
            pred = rd.answer(q, r["text"])
            ok, comp = queries.grade(q, pred)
            rows.append({"qid": q.qid, "qtype": q.qtype, "method": m, "B": B or 0, "tokens": r["tokens"],
                         "time_s": r["time_s"], "util": r.get("util", 0), "ok": int(ok), "completeness": comp,
                         "hash": r["hash"], "n": r.get("n", 0), "N": r.get("N", 0),
                         "reduce_s": r.get("reduce_s", 0.0), "solve_s": r.get("solve_s", 0.0)})
    with open(os.path.join(RESULTS, "selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # determinismo: 5 ejecuciones por metodo, mismo hash de contexto
    det = {}
    for m in ("dp", "greedy", "rag"):
        same = 0
        for qi, q in enumerate(qs):
            hs = {pipeline.select(m, tr, q, 1024, rag=rag, qvec=qvecs[qi])["hash"] for _ in range(5)}
            same += len(hs) == 1
        det[m] = same / len(qs)
    # memoria y tiempo de la DP con B = B_MAIN
    mem = []
    for q in qs:
        r = pipeline.select("dp", tr, q, B_MAIN, measure_memory=True)
        mem.append({"py_peak": r["py_peak_bytes"], "value_bytes": r["value_bytes"],
                    "decision_bytes": r["decision_bytes"], "n": r["n"], "N": r["N"],
                    "reduce_s": r["reduce_s"], "solve_s": r["solve_s"]})

    # resumenes
    full_tok = {r["qid"]: r["tokens"] for r in rows if r["method"] == "full"}
    summ = collections.defaultdict(dict)
    for m in ("full", "uniform", "rag", "greedy", "dp"):
        for B in ([0] if m in ("full", "uniform") else budgets):
            sub = [r for r in rows if r["method"] == m and r["B"] == B]
            red = [1 - r["tokens"] / full_tok[r["qid"]] for r in sub]
            summ[m][str(B)] = {
                "suff": float(np.mean([r["ok"] for r in sub])),
                "compl": float(np.mean([r["completeness"] for r in sub])),
                "tok_mean": float(np.mean([r["tokens"] for r in sub])),
                "tok_med": float(np.median([r["tokens"] for r in sub])),
                "tok_max": int(max(r["tokens"] for r in sub)),
                "red_mean": float(np.mean(red)), "red_med": float(np.median(red)),
                "time_med_ms": 1000 * float(np.median([r["time_s"] for r in sub])),
                "time_max_ms": 1000 * float(max(r["time_s"] for r in sub)),
                "solve_med_ms": 1000 * float(np.median([r["solve_s"] for r in sub])),
                "solve_max_ms": 1000 * float(max(r["solve_s"] for r in sub)),
                "reduce_med_ms": 1000 * float(np.median([r["reduce_s"] for r in sub])),
                "n_med": float(np.median([r["n"] for r in sub])), "N_med": float(np.median([r["N"] for r in sub])),
                "util_sum": int(sum(r["util"] for r in sub)),
            }
    by_type = collections.defaultdict(dict)
    for m in ("full", "uniform", "rag", "greedy", "dp"):
        B = 0 if m in ("full", "uniform") else B_MAIN if B_MAIN in budgets else budgets[-1]
        for qt in dict.fromkeys(q.qtype for q in qs):
            sub = [r for r in rows if r["method"] == m and r["B"] == B and r["qtype"] == qt]
            by_type[qt][m] = {"suff": float(np.mean([r["ok"] for r in sub])),
                              "tok_med": float(np.median([r["tokens"] for r in sub]))}
    # brecha greedy / dp en todos los (pregunta, presupuesto)
    util = {(r["qid"], r["method"], r["B"]): r["util"] for r in rows}
    ratios = [util[(q.qid, "greedy", B)] / util[(q.qid, "dp", B)]
              for q in qs for B in budgets if util[(q.qid, "dp", B)] > 0]
    grid = []
    for q in qs[:: 1 if not quick else 6]:
        for B in range(64, 2049, 64):
            d = pipeline.select("dp", tr, q, B)["util"]
            g = pipeline.select("greedy", tr, q, B)["util"]
            if d:
                grid.append(g / d)
    grid = np.array(grid)
    return {
        "budgets": budgets, "B_main": B_MAIN, "summary": summ, "by_type": by_type,
        "determinism": det,
        "memory": {"py_peak_med": float(np.median([x["py_peak"] for x in mem])),
                   "py_peak_max": int(max(x["py_peak"] for x in mem)),
                   "value_bytes_max": int(max(x["value_bytes"] for x in mem)),
                   "decision_bytes_max": int(max(x["decision_bytes"] for x in mem)),
                   "n_med": float(np.median([x["n"] for x in mem])), "n_max": int(max(x["n"] for x in mem)),
                   "N_med": float(np.median([x["N"] for x in mem])), "N_max": int(max(x["N"] for x in mem)),
                   "reduce_ms_med": 1000 * float(np.median([x["reduce_s"] for x in mem])),
                   "solve_ms_med": 1000 * float(np.median([x["solve_s"] for x in mem])),
                   "solve_ms_max": 1000 * float(max(x["solve_s"] for x in mem))},
        "greedy_ratio": {"budgets_mean": float(np.mean(ratios)), "budgets_min": float(np.min(ratios)),
                         "grid_n": int(len(grid)), "grid_mean": float(grid.mean()), "grid_min": float(grid.min()),
                         "grid_frac_sub": float((grid < 1 - 1e-12).mean()),
                         "grid_frac_95": float((grid < 0.95).mean())},
        "full_tok": {"med": float(np.median(list(full_tok.values()))), "max": int(max(full_tok.values())),
                     "min": int(min(full_tok.values()))},
    }


# ----------------------------------------------------------------------
def stage_scaling(tr, quick):
    rng = np.random.RandomState(7)
    base = rng.randint(1, 1001, size=tr.N).astype(np.int64)
    base[tr.opt_res == 0] = 0
    out = []
    weeks_list = [1, 2, 4] if quick else [1, 2, 4, 8, 16, 24]
    for W in weeks_list:
        u = base.copy()
        u[tr.opt_d0 > 7 * W - 1] = 0
        for B in ([256, 1024] if quick else [256, 1024, 4096]):
            inst, _ = knapsack.reduce_instance(tr, u, B)
            t0 = time.perf_counter()
            r = knapsack.solve(inst, B)
            ts = time.perf_counter() - t0
            from ctxopt.baselines import greedy
            t0 = time.perf_counter()
            g = greedy(inst, B)
            tg = time.perf_counter() - t0
            out.append({"weeks": W, "B": B, "n": inst.n, "N": inst.N, "height": inst.height,
                        "time_s": ts, "greedy_s": tg, "peak_rows": r["peak_rows"],
                        "value_bytes": r["value_bytes"], "decision_bytes": r["decision_bytes"],
                        "util_dp": r["util"], "util_greedy": g["util"]})
            print("  escala W=%d B=%d N=%d  dp %.3fs  greedy %.3fs" % (W, B, inst.N, ts, tg), flush=True)
    x = np.array([o["N"] * (o["B"] + 1) for o in out], dtype=float)
    y = np.array([o["time_s"] for o in out])
    slope, icpt = np.polyfit(np.log(x), np.log(y), 1)
    ns_per = float(np.median(y / x) * 1e9)
    # modelo de dos terminos t = a*n + b*N*(B+1): costo fijo por nodo (Python) y costo por celda (vectorizado)
    A = np.array([[o["n"], o["N"] * (o["B"] + 1)] for o in out], dtype=float)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([a, b])
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    big = [o for o in out if o["B"] == max(r["B"] for r in out)]
    sl_big = float(np.polyfit(np.log([o["N"] * (o["B"] + 1) for o in big]), np.log([o["time_s"] for o in big]), 1)[0])
    return {"runs": out, "loglog_slope": float(slope), "ns_per_cell": ns_per,
            "fit_us_per_node": float(a * 1e6), "fit_ns_per_cell": float(b * 1e9), "fit_r2": float(r2),
            "loglog_slope_maxB": sl_big}


# ----------------------------------------------------------------------
def stage_adaptive(tr, qs, quick):
    rd = Reader(tr.day_str)
    Bmax = 4096
    res = {str(t): {"tok": [], "ok": [], "b": []} for t in THETAS}
    for q in (qs[::3] if quick else qs):
        r = pipeline.select("dp", tr, q, Bmax, curve=True)
        cu, cc = r["curve_util"], r["curve_cost"]
        for t in THETAS:
            b, U, C = knapsack.min_budget(cu, cc, t)
            s = pipeline.select("dp", tr, q, b)
            ok, _ = queries.grade(q, rd.answer(q, s["text"]))
            res[str(t)]["tok"].append(s["tokens"])
            res[str(t)]["ok"].append(int(ok))
            res[str(t)]["b"].append(b)
    return {t: {"tok_mean": float(np.mean(v["tok"])), "tok_med": float(np.median(v["tok"])),
                "suff": float(np.mean(v["ok"])), "b_med": float(np.median(v["b"]))} for t, v in res.items()}


# ----------------------------------------------------------------------
def stage_checks(tr, tc, qs, rag):
    """Supuesto S2: suma de costos por linea contra el conteo real del texto concatenado."""
    qvecs = llm.embed(["search_query: " + q.text for q in qs])
    out = {}
    for m, B in [("dp", B_MAIN), ("rag", B_MAIN), ("uniform", 0), ("full", 0)]:
        rel, diff, over = [], [], 0
        for qi, q in enumerate(qs):
            r = pipeline.select(m, tr, q, B, rag=rag, qvec=qvecs[qi])
            real = tc.count(r["text"] + "\n")
            diff.append(r["tokens"] - real)
            rel.append(abs(r["tokens"] - real) / real)
            over += int(B > 0 and real > B)
        out[m] = {"rel_max": float(max(rel)), "rel_mean": float(np.mean(rel)),
                  "diff_min": int(min(diff)), "diff_max": int(max(diff)), "real_over_B": over}
    # ejemplo para el reporte: contexto de la DP con B = 512 en la primera pregunta de horas sobre umbral
    q = next(x for x in qs if x.qtype == "horas_umbral")
    r = pipeline.select("dp", tr, q, 512)
    rd = Reader(tr.day_str)
    example = {"qid": q.qid, "text": q.text, "answer": q.answer, "B": 512, "tokens": r["tokens"],
               "context": r["text"], "reader": rd.answer(q, r["text"])}
    return {"token_additivity": out, "example": example}


# ----------------------------------------------------------------------
LLM_CONDS = [
    # (metodo, B, temperatura, repeticiones)
    ("dp", 2048, 0.0, 5), ("greedy", 2048, 0.0, 5), ("rag", 2048, 0.0, 5),
    ("uniform", 0, 0.0, 5), ("full", 0, 0.0, 5),
    ("dp", 512, 0.0, 5), ("rag", 512, 0.0, 5),
    ("dp", 2048, 0.7, 5), ("rag", 2048, 0.7, 5), ("full", 0, 0.7, 5),
]


def cond_key(m, B, T):
    return "%s@%d/T%.1f" % (m, B, T)


def stage_llm(tr, tc, qs, rag, quick):
    path = os.path.join(RESULTS, "llm_runs.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf8"):
            d = json.loads(line)
            done.add((d["qid"], d["cond"], d["rep"]))
    qvecs = llm.embed(["search_query: " + q.text for q in qs])
    sel_qs = qs[::5] if quick else qs
    M = llm.MLXModel()
    f = open(path, "a", encoding="utf8")
    for qi, q in enumerate(qs):
        if q not in sel_qs:
            continue
        ctx_cache = {}
        for m, B, T, R in LLM_CONDS:
            key = cond_key(m, B, T)
            if (m, B) not in ctx_cache:
                ctx_cache[(m, B)] = pipeline.select(m, tr, q, B, rag=rag, qvec=qvecs[qi])
            sel = ctx_cache[(m, B)]
            prompt = llm.build_prompt(sel["text"], q)
            ptoks = tc.count(prompt)
            for rep in range(R):
                if (q.qid, key, rep) in done:
                    continue
                rec = {"qid": q.qid, "qtype": q.qtype, "cond": key, "method": m, "B": B, "T": T, "rep": rep,
                       "ctx_tokens": sel["tokens"], "prompt_tokens_own": ptoks, "prompt_hash": llm.prompt_hash(prompt)}
                if ptoks > CTX_MAX:
                    rec.update({"skipped": "contexto excede %d tokens" % CTX_MAX})
                else:
                    seed = 0 if T == 0 else rep + 1
                    out = M.complete(prompt, temperature=T, seed=seed)
                    pred = llm.parse_answer(out["text"], q.kind, q.keys)
                    ok, comp = queries.grade(q, pred)
                    rec.update({"text": out["text"], "pred": llm.canon(pred), "ok": int(ok), "completeness": comp,
                                "latency_s": out["latency_s"], "prompt_tokens": out["prompt_tokens"],
                                "completion_tokens": out["completion_tokens"], "model": out["model"], "seed": seed,
                                "peak_mem_gb": out["peak_mem_gb"], "prompt_tps": out["prompt_tps"]})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        print("  llm %s listo" % q.qid, flush=True)
    f.close()
    return summarize_llm(qs)


def summarize_llm(qs):
    path = os.path.join(RESULTS, "llm_runs.jsonl")
    recs = [json.loads(l) for l in open(path, encoding="utf8")]
    by = collections.defaultdict(list)
    for r in recs:
        by[r["cond"]].append(r)
    out = {}
    for cond, rs in by.items():
        ran = [r for r in rs if "skipped" not in r]
        skipped_q = sorted({r["qid"] for r in rs if "skipped" in r})
        perq = collections.defaultdict(list)
        for r in ran:
            perq[r["qid"]].append(r)
        agree, all_same, lat0 = [], [], []
        for qid, xs in perq.items():
            c = collections.Counter(x["pred"] for x in xs)
            agree.append(c.most_common(1)[0][1] / len(xs))
            all_same.append(len(c) == 1)
            first = [x for x in xs if x["rep"] == 0]
            if first:
                lat0.append(first[0]["latency_s"])
        out[cond] = {
            "n_queries": len(perq), "n_runs": len(ran), "skipped_queries": skipped_q,
            "acc": float(np.mean([r["ok"] for r in ran])) if ran else None,
            "compl": float(np.mean([r["completeness"] for r in ran])) if ran else None,
            "agree": float(np.mean(agree)) if agree else None,
            "all_same": float(np.mean(all_same)) if all_same else None,
            "prompt_tok_mean": float(np.mean([r["prompt_tokens"] for r in ran])) if ran else None,
            "lat_first_med_s": float(np.median(lat0)) if lat0 else None,
            "lat_first_mean_s": float(np.mean(lat0)) if lat0 else None,
            "null_rate": float(np.mean([r["pred"] == "null" for r in ran])) if ran else None,
        }
    # comparacion justa contra full: solo preguntas donde full corrio
    full_q = {r["qid"] for r in recs if r["cond"] == "full@0/T0.0" and "skipped" not in r}
    fair = {}
    for cond in by:
        rs = [r for r in by[cond] if r["qid"] in full_q and "skipped" not in r]
        if rs:
            fair[cond] = {"acc": float(np.mean([r["ok"] for r in rs])),
                          "compl": float(np.mean([r["completeness"] for r in rs])),
                          "ctx_tok_mean": float(np.mean([r["ctx_tokens"] for r in rs]))}
    by_type = collections.defaultdict(dict)
    for cond in by:
        for qt in dict.fromkeys(q.qtype for q in qs):
            rs = [r for r in by[cond] if r["qtype"] == qt and "skipped" not in r]
            if rs:
                by_type[qt][cond] = float(np.mean([r["ok"] for r in rs]))
    return {"conds": out, "fair_vs_full": fair, "full_queries": sorted(full_q), "by_type": by_type}


def llm_config():
    from importlib.metadata import version
    from huggingface_hub import snapshot_download
    path = snapshot_download(llm.MLX_REPO)
    c = json.load(open(os.path.join(path, "config.json")))
    return {"backend": "mlx-lm %s, mlx %s" % (version("mlx-lm"), version("mlx")),
            "model": llm.MLX_REPO, "revision": os.path.basename(path), "quantization": c.get("quantization"),
            "embeddings": "nomic-embed-text-v1.5 (LM Studio, %s)" % llm.URL,
            "ctx_max": CTX_MAX, "system_prompt": llm.SYSTEM, "top_p": 1.0, "max_tokens": 80,
            "prefill_step": 512, "no_think": True}


# ----------------------------------------------------------------------
B_SEM = 3072             # presupuesto de la etapa semantic (docs/criterio_preguntas.md, seccion 7)
SEM_BUDGETS = [512, 1024, 2048, 3072, 4096]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _rate_by(items, key, val):
    out = collections.defaultdict(list)
    for it in items:
        out[it[key]].append(it[val])
    return {k: {"n": len(v), "rate": _mean(v)} for k, v in sorted(out.items())}


class SemRuns:
    """Registro reanudable de llamadas al LLM de la etapa semantic (results/semantic_runs.jsonl)."""

    def __init__(self, path):
        self.path = path
        self.done = {}
        if os.path.exists(path):
            for line in open(path, encoding="utf8"):
                d = json.loads(line)
                self.done[(d["id"], d["cond"], d["prompt_hash"])] = d
        self.f = open(path, "a", encoding="utf8")
        self.M = None

    def model(self):
        if self.M is None:
            self.M = llm.MLXModel()
        return self.M

    def get(self, rid, cond, prompt, fn):
        h = llm.prompt_hash(prompt)
        k = (rid, cond, h)
        if k not in self.done:
            rec = {"id": rid, "cond": cond, "prompt_hash": h, **fn()}
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
            self.done[k] = rec
        return self.done[k]


def stage_semantic(tc, quick, use_llm=True):
    ds = data.load(DATA, econ=True)
    tr = ctree.TelemetryTree(ds, tc, cache_dir=CACHE, verbose=True)
    S = tr.day_str
    qs = queries.generate_econ(ds)
    canon = {q.qid: q for q in qs}
    ckey = {q.qid: semantic.query_key(q, S) for q in qs}
    # el archivo canonico debe coincidir con el generador
    for r in semantic.read_csv(os.path.join(semantic.SEM_DIR, "canonical.csv")):
        assert ckey[r["qid"]] == r["frame"] and canon[r["qid"]].text == r["text"], r["qid"]
    para = semantic.load_paraphrases()
    contrast = semantic.load_contrast()
    if quick:
        keep = set(list(canon)[::4])
        para = [p for p in para if p["qid"] in keep]
        contrast = contrast[::4]
    O = queries.OracleEcon(ds)
    rd = Reader(S)
    P = nlparse.RuleParser(S)

    # contexto de la DP por marco (cache)
    ctx = {}

    def context(key, B=B_SEM):
        if key is None:
            return None
        if (key, B) not in ctx:
            op, parts = semantic.parse_frame_key(key, S)
            q = queries.Query("ctx", "ctx", "", parts, "num", None, op=op, family="ctx")
            ctx[(key, B)] = pipeline.select("dp", tr, q, B)
        return ctx[(key, B)]

    # 1) suficiencia del contexto de la DP (lector exacto) por presupuesto
    cq = list(qs)
    for row in contrast:
        cq += semantic.contrast_queries(ds, row, O)
    suff = {}
    for B in SEM_BUDGETS:
        oks, toks = [], []
        for q in cq:
            r = context(semantic.query_key(q, S), B)
            oks.append(int(queries.grade(q, rd.answer(q, r["text"]))[0]))
            toks.append(r["tokens"])
        suff[str(B)] = {"suff_canonical": float(np.mean(oks[:len(qs)])), "suff_all": float(np.mean(oks)),
                        "tok_med": float(np.median(toks)), "tok_max": int(max(toks))}
        print("  suficiencia B=%d: %.3f" % (B, suff[str(B)]["suff_all"]), flush=True)
    full_ok = [int(queries.grade(q, rd.answer(q, tr.render(queries_full(tr, q))))[0]) for q in cq]

    # 2) analizador por reglas: canonicas + parafrasis
    items = [{"id": q.qid, "qid": q.qid, "category": "canonica", "today": None, "text": q.text} for q in qs]
    items += [{"id": p["pid"], "qid": p["qid"], "category": p["category"], "today": p["today"], "text": p["text"]}
              for p in para]
    t0 = time.perf_counter()
    for it in items:
        q = canon[it["qid"]]
        it.update(family=q.family, split=queries.split_of(q.qid))
        it["parsed"] = P.parse_key(it["text"], it["today"])
        it["why"] = P.why
        it["parse_ok"] = int(it["parsed"] == ckey[q.qid])
        it["parse_none"] = int(it["parsed"] is None)
        c0, c1 = context(ckey[q.qid]), context(it["parsed"])
        it["ctx_hash"] = c1["hash"] if c1 else None
        it["invariant"] = int(c1 is not None and c1["hash"] == c0["hash"])
    parse_ms = 1000 * (time.perf_counter() - t0) / len(items)
    paras = [it for it in items if it["category"] != "canonica"]

    # 3) pares contrastivos (reglas)
    pairs = []
    for row in contrast:
        pa, pb = P.parse_key(row["text_a"], row["today"]), P.parse_key(row["text_b"], row["today"])
        ca, cb = context(pa), context(pb)
        ra, rb = context(row["frame_a"]), context(row["frame_b"])
        pairs.append({"pair_id": row["pair_id"], "axis": row["axis"], "split": row["split"],
                      "ok_a": int(pa == row["frame_a"]), "ok_b": int(pb == row["frame_b"]),
                      "distinct": int(pa is not None and pb is not None and pa != pb),
                      "discriminates": int(pa == row["frame_a"] and pb == row["frame_b"]),
                      "collapsed": int(pa is not None and pa == pb),
                      "ctx_differs_ref": int(ra["hash"] != rb["hash"]),
                      "ctx_differs": int(ca is not None and cb is not None and ca["hash"] != cb["hash"]),
                      "parsed_a": pa, "parsed_b": pb})

    out = {
        "B": B_SEM, "n_canonical": len(qs), "n_paraphrases": len(paras), "n_pairs": len(pairs),
        "parser_sha1": hashlib.sha1(open(nlparse.__file__, "rb").read()).hexdigest(),
        "tree": tr.describe(),
        "sufficiency": suff, "full_context_reader": float(np.mean(full_ok)),
        "parser_rules": {
            "acc_canonical": _mean([it["parse_ok"] for it in items if it["category"] == "canonica"]),
            "acc_paraphrases": _mean([it["parse_ok"] for it in paras]),
            "none_paraphrases": _mean([it["parse_none"] for it in paras]),
            "wrong_frame_paraphrases": _mean([int(not it["parse_ok"] and not it["parse_none"]) for it in paras]),
            "by_split": _rate_by(paras, "split", "parse_ok"),
            "by_category": _rate_by(paras, "category", "parse_ok"),
            "by_family": _rate_by(paras, "family", "parse_ok"),
            "ms_per_item": parse_ms,
        },
        "invariance": {
            "rate": _mean([it["invariant"] for it in paras]),
            "by_split": _rate_by(paras, "split", "invariant"),
            "by_category": _rate_by(paras, "category", "invariant"),
            "by_family": _rate_by(paras, "family", "invariant"),
            "invariant_but_wrong_frame": int(sum(it["invariant"] and not it["parse_ok"] for it in paras)),
        },
        "contrast_rules": {
            "discrimination": _mean([p["discriminates"] for p in pairs]),
            "collapsed": _mean([p["collapsed"] for p in pairs]),
            "ctx_differs": _mean([p["ctx_differs"] for p in pairs]),
            "ctx_differs_reference_frames": _mean([p["ctx_differs_ref"] for p in pairs]),
            "by_axis": {ax: {"n": len(v), "discrimination": _mean([p["discriminates"] for p in v]),
                             "ctx_differs": _mean([p["ctx_differs"] for p in v]),
                             "ctx_differs_reference_frames": _mean([p["ctx_differs_ref"] for p in v])}
                        for ax, v in _group(pairs, "axis").items()},
            "by_split": _rate_by(pairs, "split", "discriminates"),
        },
        "failures_rules": [{k: it[k] for k in ("id", "split", "category", "parsed", "why", "text")}
                           for it in paras if not it["parse_ok"]],
        "failures_contrast": [p for p in pairs if not p["discriminates"]],
    }
    print("  analizador: %.3f parafrasis, invariancia %.3f, discriminacion %.3f" % (
        out["parser_rules"]["acc_paraphrases"], out["invariance"]["rate"],
        out["contrast_rules"]["discrimination"]), flush=True)
    if not use_llm:
        _write_items(items)
        return out

    runs = SemRuns(os.path.join(RESULTS, "semantic_runs.jsonl"))

    # 4) capa opcional: Qwen3-1.7B como analizador (JSON, T = 0)
    lp_items = []
    for it in items:
        prompt = nlparse.llm_prompt(it["text"], it["today"])

        def run_parser(text=it["text"], today=it["today"]):
            LP = nlparse.LLMParser(runs.model(), S)
            k = LP.parse_key(text, today)
            return {"parsed": k, "raw": LP.raw, "latency_s": LP.latency}
        rec = runs.get(it["id"], "llm_parser", prompt, run_parser)
        it["llm_parsed"] = rec["parsed"]
        it["llm_parse_ok"] = int(rec["parsed"] == ckey[it["qid"]])
        lp_items.append(rec)
    lp_pairs = []
    for row in contrast:
        res = {}
        for side in "ab":
            text = row["text_" + side]

            def run_parser(text=text, today=row["today"]):
                LP = nlparse.LLMParser(runs.model(), S)
                k = LP.parse_key(text, today)
                return {"parsed": k, "raw": LP.raw, "latency_s": LP.latency}
            res[side] = runs.get(row["pair_id"] + side, "llm_parser", nlparse.llm_prompt(text, row["today"]),
                                 run_parser)["parsed"]
        lp_pairs.append({"axis": row["axis"], "discriminates": int(res["a"] == row["frame_a"] and
                                                                   res["b"] == row["frame_b"])})
    lparas = [it for it in items if it["category"] != "canonica"]
    out["parser_llm"] = {
        "model": llm.MLX_REPO,
        "acc_canonical": _mean([it["llm_parse_ok"] for it in items if it["category"] == "canonica"]),
        "acc_paraphrases": _mean([it["llm_parse_ok"] for it in lparas]),
        "none_paraphrases": _mean([int(it["llm_parsed"] is None) for it in lparas]),
        "by_split": _rate_by(lparas, "split", "llm_parse_ok"),
        "by_category": _rate_by(lparas, "category", "llm_parse_ok"),
        "by_family": _rate_by(lparas, "family", "llm_parse_ok"),
        "contrast_discrimination": _mean([p["discriminates"] for p in lp_pairs]),
        "contrast_by_axis": {ax: _mean([p["discriminates"] for p in v]) for ax, v in _group(lp_pairs, "axis").items()},
        "latency_med_s": float(np.median([r["latency_s"] for r in lp_items])),
    }
    print("  analizador LLM: %.3f" % out["parser_llm"]["acc_paraphrases"], flush=True)

    # 5) respuestas del LLM: canonica, parafrasis de punta a punta y parafrasis con el contexto canonico
    def answer(rid, cond, text, today, key, q_ref):
        sel = context(key)
        op = semantic.parse_frame_key(key, S)[0] if key else q_ref.op
        qf = queries.Query(rid, "p", text, [], "comp" if op in ("argmax", "argmin") else "num", None)
        prompt = llm.build_prompt(sel["text"] if sel else "", qf, today=today)

        def run():
            o = runs.model().complete(prompt, temperature=0.0, seed=0)
            pred = llm.parse_answer(o["text"], qf.kind)
            return {"text": o["text"], "pred": pred, "latency_s": o["latency_s"],
                    "prompt_tokens": o["prompt_tokens"]}
        rec = runs.get(rid, cond, prompt, run)
        ok = queries.grade(q_ref, rec["pred"])[0]
        return int(ok), rec["pred"]

    for it in items:
        q = canon[it["qid"]]
        it["llm_ok"], it["llm_pred"] = answer(it["id"], "e2e", it["text"], it["today"], it["parsed"], q)
        if it["category"] != "canonica":
            it["llm_ok_cctx"], _ = answer(it["id"], "canon_ctx", it["text"], it["today"], ckey[q.qid], q)
    canon_pred = {it["qid"]: llm.canon(it["llm_pred"]) for it in items if it["category"] == "canonica"}
    canon_ok = {it["qid"]: it["llm_ok"] for it in items if it["category"] == "canonica"}
    for it in paras:
        it["llm_agree"] = int(llm.canon(it["llm_pred"]) == canon_pred[it["qid"]])
        it["llm_canon_ok"] = canon_ok[it["qid"]]
    cpairs = []
    for row, pr in zip(contrast, pairs):
        qa, qb = semantic.contrast_queries(ds, row, O)
        oka, preda = answer(row["pair_id"] + "a", "e2e", row["text_a"], row["today"], pr["parsed_a"], qa)
        okb, predb = answer(row["pair_id"] + "b", "e2e", row["text_b"], row["today"], pr["parsed_b"], qb)
        cpairs.append({"axis": row["axis"], "ok_a": oka, "ok_b": okb, "both": oka * okb,
                       "b_as_a": int(not okb and queries.grade(qa, predb)[0]),
                       "same_pred": int(llm.canon(preda) == llm.canon(predb))})

    def drop_table(group_key):
        out_ = {}
        for g, v in _group(paras, group_key).items():
            out_[g] = {"n": len(v), "acc_canonical": _mean([x["llm_canon_ok"] for x in v]),
                       "acc_e2e": _mean([x["llm_ok"] for x in v]), "acc_canon_ctx": _mean([x["llm_ok_cctx"] for x in v]),
                       "agree_with_canonical": _mean([x["llm_agree"] for x in v])}
            out_[g]["drop_e2e"] = out_[g]["acc_canonical"] - out_[g]["acc_e2e"]
            out_[g]["drop_wording"] = out_[g]["acc_canonical"] - out_[g]["acc_canon_ctx"]
        return out_
    acc_c = _mean(list(canon_ok.values()))
    out["llm"] = {
        "model": llm.MLX_REPO, "T": 0.0,
        "acc_canonical": acc_c,
        "acc_canonical_by_family": {f: _mean([canon_ok[q.qid] for q in qs if q.family == f]) for f in queries.FAMILIES},
        "acc_paraphrase_e2e": _mean([it["llm_ok"] for it in paras]),
        "acc_paraphrase_canon_ctx": _mean([it["llm_ok_cctx"] for it in paras]),
        "acc_canonical_paired": _mean([it["llm_canon_ok"] for it in paras]),
        "agree_with_canonical": _mean([it["llm_agree"] for it in paras]),
        "by_family": drop_table("family"), "by_category": drop_table("category"), "by_split": drop_table("split"),
        "contrast": {"acc_a": _mean([p["ok_a"] for p in cpairs]), "acc_b": _mean([p["ok_b"] for p in cpairs]),
                     "both": _mean([p["both"] for p in cpairs]), "b_answered_as_a": _mean([p["b_as_a"] for p in cpairs]),
                     "same_pred": _mean([p["same_pred"] for p in cpairs]),
                     "by_axis": {ax: {"both": _mean([p["both"] for p in v]), "b_as_a": _mean([p["b_as_a"] for p in v]),
                                      "same_pred": _mean([p["same_pred"] for p in v])}
                                 for ax, v in _group(cpairs, "axis").items()}},
        "prompt_tok_med": float(np.median([r["prompt_tokens"] for r in runs.done.values() if r["cond"] == "e2e"])),
        "lat_med_s": float(np.median([r["latency_s"] for r in runs.done.values() if r["cond"] == "e2e"])),
    }
    out["llm"]["drop_e2e"] = out["llm"]["acc_canonical_paired"] - out["llm"]["acc_paraphrase_e2e"]
    out["llm"]["drop_wording"] = out["llm"]["acc_canonical_paired"] - out["llm"]["acc_paraphrase_canon_ctx"]
    print("  LLM: canonica %.3f, parafrasis %.3f (contexto canonico %.3f)" % (
        acc_c, out["llm"]["acc_paraphrase_e2e"], out["llm"]["acc_paraphrase_canon_ctx"]), flush=True)
    _write_items(items)
    return out


B_STRESS = 2048
SYSTEM_SEEDS = {"design": (2039, 2038), "holdout": (3039, 3038), "holdout2": (4039, 4038), "holdout3": (6039, 6038),
                "holdout4": (8039, 8038), "holdout5": (9039, 9038), "holdout6": (11039, 11038),
                "holdout7": (12039, 12038)}
PARSER_LORA = os.path.join(RESULTS, "parser_lora")


def system_items(ds_e, ds_b, which):
    """Preguntas del sistema completo: (id, conjunto, familia, categoria, texto, today, Query de referencia)."""
    se, ss = SYSTEM_SEEDS[which]
    eq = {q.qid: q for q in queries.generate_econ(ds_e, seed=se)}
    sq = {q.qid: q for q in queries.generate(ds_b, seed=ss)}
    d = semantic.SEM_DIR if which == "design" else os.path.join(semantic.SEM_DIR, which)
    pe = semantic.read_csv(os.path.join(d, "paraphrases.csv" if which == "design" else "paraphrases_econ.csv"))
    ps = semantic.read_csv(os.path.join(d, "stress_paraphrases.csv" if which == "design" else "paraphrases_stress.csv"))
    items = []
    for q in eq.values():
        items.append((q.qid, "econ", q.family, "canonica", q.text, None, q))
    for r in pe:
        items.append((r["pid"], "econ", eq[r["qid"]].family, r["category"], r["text"], r["today"] or None, eq[r["qid"]]))
    for q in sq.values():
        items.append((q.qid, "estres", q.qtype, "canonica", q.text, None, q))
    for r in ps:
        items.append((r["pid"], "estres", sq[r["qid"]].qtype, r["category"], r["text"], r["today"] or None,
                      sq[r["qid"]]))
    if which == "design":
        O = queries.OracleEcon(ds_e)
        for row in semantic.load_contrast():
            qa, qb = semantic.contrast_queries(ds_e, row, O)
            items.append((row["pair_id"] + "a", "contraste", row["axis"], "contraste", row["text_a"], row["today"], qa))
            items.append((row["pair_id"] + "b", "contraste", row["axis"], "contraste", row["text_b"], row["today"], qb))
    return items


def answer_format(op, parts, ref):
    if op is None:
        return ref.kind, ref.keys
    if op in ("argmax", "argmin"):
        return "comp", None
    if op == "multi":
        return "multi", [p.key for p in parts]
    k = parts[0].kind
    return ("time" if k == "time_max" else "date" if k == "argmax_day" else "num"), None


def verify_sha1sums(which):
    """Los archivos de un retenido deben ser los que se congelaron (SHA1SUMS, rutas desde la raiz)."""
    path = os.path.join(semantic.SEM_DIR, which, "SHA1SUMS")
    for line in open(path, encoding="utf8"):
        h, f = line.split()
        got = hashlib.sha1(open(os.path.join(ROOT, f), "rb").read()).hexdigest()
        assert got == h, "%s cambio desde que se congelo (%s != %s)" % (f, got, h)


def stage_system(tc, which, quick, use_llm_parser=True, tag=None):
    if which != "design":
        verify_sha1sums(which)
    ds_e = data.load(DATA, econ=True)
    ds_b = data.load(DATA)
    tr = ctree.TelemetryTree(ds_e, tc, cache_dir=CACHE, verbose=True)
    S = tr.day_str
    items = system_items(ds_e, ds_b, which)
    if quick:
        items = items[::7]
    ex = tools.Executor(tr)
    runs = SemRuns(os.path.join(RESULTS, "system_runs.jsonl"))
    parsers = {"reglas": nlparse.RuleParser(S)}
    if use_llm_parser:
        adapter = PARSER_LORA if os.path.exists(os.path.join(PARSER_LORA, "adapters.safetensors")) else None
        PM = llm.MLXModel(adapter_path=adapter)
        sig = hashlib.sha1(open(os.path.join(adapter, "adapters.safetensors"), "rb").read()).hexdigest()[:12] \
            if adapter else "base"
        parsers["qwen3"] = llmparse.ConstrainedLLMParser(PM, S, few_shot=adapter is None)
        parsers["qwen3"].sig = sig
    ctx_cache = {}

    def context(key, tool, B):
        if key is None:
            return None
        k = (key, tool, B)
        if k not in ctx_cache:
            op, parts = semantic.parse_frame_key(key, S)
            q = queries.Query("ctx", "ctx", "", parts, "num", None, op=op, family="ctx")
            ctx_cache[k] = pipeline.select("dp_tool" if tool else "dp", tr, q, B, tool=(ex, tc), op=op)
        return ctx_cache[k]

    rows = []
    t0 = time.time()
    for n, (iid, group, fam, cat, text, today, ref) in enumerate(items):
        want = semantic.normalize_key(semantic.query_key(ref, S), S)
        B = B_STRESS if group == "estres" else B_SEM
        row = {"id": iid, "group": group, "family": fam, "category": cat, "split": which}
        for pname, P in parsers.items():
            if pname == "reglas":
                key = P.parse_key(text, today)
            else:
                rec = runs.get(iid, "parser_qwen3", P.prompt(text) + "|" + str(today) + "|" + P.sig + "|" +
                               hashlib.sha1(open(llmparse.__file__, "rb").read()).hexdigest(),
                               lambda: {"parsed": P.parse_key(text, today)})
                key = rec["parsed"]
            row["parse_" + pname] = int(key == want)
            row["parsed_" + pname] = key
            op_parts = semantic.parse_frame_key(key, S) if key else (None, None)
            kind, keys = answer_format(op_parts[0], op_parts[1], ref)
            for tool in (False, True):
                sel = context(key, tool, B)
                qf = queries.Query(iid, "p", text, [], kind, {k_: 0 for k_ in keys} if keys else None)
                prompt = llm.build_prompt(sel["text"] if sel else "", qf, today=today, tool=tool)

                def run(prompt=prompt, kind=kind, keys=keys):
                    o = runs.model().complete(prompt, temperature=0.0, seed=0, max_tokens=120)
                    return {"text": o["text"], "pred": llm.parse_answer(o["text"], kind, keys),
                            "prompt_tokens": o["prompt_tokens"], "latency_s": o["latency_s"]}
                rec = runs.get(iid, "answer", prompt, run)
                row["ok_%s_%s" % (pname, "tool" if tool else "notool")] = int(queries.grade(ref, rec["pred"])[0])
                row["tok_%s_%s" % (pname, "tool" if tool else "notool")] = sel["tokens"] if sel else 0
        rows.append(row)
        if n % 50 == 0:
            print("  sistema %s %d/%d  %.0f s" % (which, n, len(items), time.time() - t0), flush=True)
    with open(os.path.join(RESULTS, "system_items_%s.csv" % (tag or which)), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    conds = [k for k in rows[0] if k.startswith("ok_")]
    out = {"n": len(rows), "B_econ": B_SEM, "B_stress": B_STRESS, "parsers": list(parsers),
           "adapter_sig": getattr(parsers.get("qwen3"), "sig", None),
           "tools_sha1": hashlib.sha1(open(tools.__file__, "rb").read()).hexdigest(),
           "parser_sha1": hashlib.sha1(open(nlparse.__file__, "rb").read()).hexdigest(),
           "llmparse_sha1": hashlib.sha1(open(llmparse.__file__, "rb").read()).hexdigest()}
    for g in ("econ", "estres", "contraste", "todas"):
        sub = [r for r in rows if g == "todas" or r["group"] == g]
        if not sub:
            continue
        out[g] = {"n": len(sub)}
        for pname in parsers:
            out[g]["parse_" + pname] = _mean([r["parse_" + pname] for r in sub])
        for c in conds:
            out[g][c] = _mean([r[c] for r in sub])
        out[g]["by_category"] = {cat: {c: _mean([r[c] for r in v]) for c in conds + ["parse_" + p for p in parsers]}
                                 for cat, v in _group(sub, "category").items()}
        out[g]["by_family"] = {fam: {c: _mean([r[c] for r in v]) for c in conds + ["parse_" + p for p in parsers]}
                               for fam, v in _group(sub, "family").items()}
    out["failures"] = {c: [r["id"] for r in rows if not r[c]] for c in conds + ["parse_" + p for p in parsers]}
    return out


def stage_stress_frames(tc):
    """Conjunto de estres con el marco canonico (como en el Midterm 1), sin y con herramienta."""
    ds_b = data.load(DATA)
    tr = ctree.TelemetryTree(ds_b, tc, cache_dir=CACHE)
    qs = queries.generate(ds_b)
    ex = tools.Executor(tr)
    runs = SemRuns(os.path.join(RESULTS, "system_runs.jsonl"))
    out = {}
    for tool in (False, True):
        oks = collections.defaultdict(list)
        for q in qs:
            op = semantic.query_op(q)
            sel = pipeline.select("dp_tool" if tool else "dp", tr, q, B_STRESS, tool=(ex, tc), op=op)
            prompt = llm.build_prompt(sel["text"], q, tool=tool)

            def run(prompt=prompt, q=q):
                o = runs.model().complete(prompt, temperature=0.0, seed=0, max_tokens=120)
                return {"text": o["text"], "pred": llm.parse_answer(o["text"], q.kind, q.keys)}
            rec = runs.get(q.qid, "stress_canon_frame", prompt, run)
            oks[q.qtype].append(int(queries.grade(q, rec["pred"])[0]))
        allv = [x for v in oks.values() for x in v]
        out["tool" if tool else "notool"] = {"acc": float(np.mean(allv)),
                                             "by_type": {k: float(np.mean(v)) for k, v in oks.items()}}
    return out


def _group(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return dict(sorted(g.items()))


def _write_items(items):
    fields = ["id", "qid", "split", "family", "category", "today", "text", "parsed", "why", "parse_ok", "invariant",
              "llm_parsed", "llm_parse_ok", "llm_ok", "llm_ok_cctx", "llm_agree"]
    with open(os.path.join(RESULTS, "semantic_items.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)


def queries_full(tr, q):
    from ctxopt.baselines import full
    return full(tr, q)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default="select,scaling,adaptive,checks,llm")
    ap.add_argument("--no-llm", action="store_true", help="etapa semantic sin las capas del LLM")
    ap.add_argument("--set", default="design", choices=list(SYSTEM_SEEDS),
                    help="conjunto de la etapa system")
    ap.add_argument("--no-llm-parser", action="store_true", help="etapa system solo con el analizador por reglas")
    ap.add_argument("--tag", default=None, help="clave de la etapa system en results.json y nombre de "
                                                "system_items_<tag>.csv (por omision, el conjunto); no borra otras")
    a = ap.parse_args()
    stages = a.stages.split(",")
    t0 = time.time()
    ds, tc, tr, qs, rag = load_all(with_rag=bool({"select", "llm", "checks"} & set(stages)))
    R = load_results()
    R["dataset"] = {"days": tr.nd, "start": tr.day_str[0], "end": tr.day_str[-1],
                    "compartments": 6, **tr.describe(), "tokenizer": os.path.basename(tc.path)}
    R["queries"] = [q.to_json() for q in qs]
    R["machine"] = {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version()}
    R["quick"] = a.quick
    if "select" in stages:
        print("etapa select", flush=True)
        R["select"] = stage_select(tr, qs, rag, a.quick)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "scaling" in stages:
        print("etapa scaling", flush=True)
        R["scaling"] = stage_scaling(tr, a.quick)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "adaptive" in stages:
        print("etapa adaptive", flush=True)
        R["adaptive"] = stage_adaptive(tr, qs, a.quick)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "checks" in stages:
        print("etapa checks", flush=True)
        R["checks"] = stage_checks(tr, tc, qs, rag)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "llm" in stages:
        print("etapa llm", flush=True)
        R["llm_config"] = llm_config()
        R["llm"] = stage_llm(tr, tc, qs, rag, a.quick)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "semantic" in stages:
        print("etapa semantic", flush=True)
        R["semantic"] = stage_semantic(tc, a.quick, use_llm=not a.no_llm)
        jdump(R, os.path.join(RESULTS, "results.json"))
    if "system" in stages:
        print("etapa system (%s)" % a.set, flush=True)
        key = a.tag or a.set
        R.setdefault("system", {})[key] = stage_system(tc, a.set, a.quick, use_llm_parser=not a.no_llm_parser,
                                                       tag=a.tag)
        R["system"][key]["set"] = a.set
        if a.set == "design":
            R["system"]["stress_canonical_frames" + ("_" + a.tag if a.tag else "")] = stage_stress_frames(tc)
        jdump(R, os.path.join(RESULTS, "results.json"))
    R.setdefault("runs_log", []).append({"stages": stages, "quick": a.quick, "s": time.time() - t0})
    if {"select", "llm"} <= set(stages):
        R["elapsed_s"] = time.time() - t0
    jdump(R, os.path.join(RESULTS, "results.json"))
    print("listo en %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
