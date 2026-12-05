# -*- coding: utf-8 -*-
"""Seleccion de contexto por metodo: dp, dp_tool (DP con opcion de herramienta), greedy, greedy_tool (greedy con
la misma opcion de herramienta), rag, full, uniform."""
import hashlib
import time
import tracemalloc

import numpy as np

from . import baselines, knapsack
from .utility import utility

METHODS = ["full", "uniform", "rag", "greedy", "dp"]


def tool_utility(tree, q, tool, op):
    """Utilidad y opciones de calculo de dp_tool y greedy_tool: (u, extra para reduce_instance, calc, textos,
    nodos y costos de las opciones de calculo, con id global negativo)."""
    from . import tools
    from .utility import W_REL, W_RED
    calc = tools.calc_options(tree, op, q.parts, tool[0], tool[1])
    # con el calculo exacto, los datos de la variable pedida son redundantes (W_RED) y las variables
    # relacionadas, que solo sirven para explicar, se omiten (w_rel = 0)
    u = np.rint(utility(tree, q, w_rel=0.0 if calc else W_REL) * (W_RED if calc else 1.0)).astype(np.int64)
    ext, calc_text, calc_node, calc_cost = {}, {}, {}, {}
    for k, (i, text, c, uu, close) in enumerate(calc):
        g = -(k + 1)
        ext.setdefault(i, []).append((g, c, uu, close))
        calc_text[g], calc_node[g], calc_cost[g] = text, i, c
    return u, ext, calc, calc_text, calc_node, calc_cost


def select(method, tree, q, B, rag=None, qvec=None, measure_memory=False, curve=False, tool=None, op=None,
           theta=None):
    """Devuelve dict con opts, contexto, tokens (suma de costos), tiempo y extras.
    dp_tool necesita tool = (tools.Executor, tokens.TokenCounter) y la operacion op de la pregunta.
    Con herramienta, los datos de las partes ya calculadas valen W_RED (son redundantes con el
    calculo), las variables relacionadas no entran (w_rel = 0) y, si se da theta, el presupuesto es el menor b con U*(b) >= theta U*(B) (regla de M3)."""
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    extra = {}
    if method in ("dp_tool", "greedy_tool"):
        u, ext, calc, calc_text, calc_node, calc_cost = tool_utility(tree, q, tool, op)
        answer, which = tool[0].last_answer, list(tool[0].last_which)
        inst, _ = knapsack.reduce_instance(tree, u, B, extra=ext)
        b_used = B
        t_red = time.perf_counter()
        if theta is not None and method == "dp_tool":
            rc = knapsack.solve(inst, B, curve=True)
            b_used = knapsack.min_budget(rc["curve_util"], rc["curve_cost"], theta)[0]
            inst, _ = knapsack.reduce_instance(tree, u, b_used, extra=ext)
        r = knapsack.solve(inst, b_used) if method == "dp_tool" else baselines.greedy(inst, b_used)
        extra["reduce_s"] = t_red - t0
        extra["solve_s"] = r["time_s"]
        opts = r["opts"]
        lines = sorted((calc_node[o] if o < 0 else int(tree.opt_node[o]), o) for o in opts)
        body = "\n".join(calc_text[o] if o < 0 else tree.opt_text[o] for _, o in lines).split("\n")
        # el resultado de la herramienta va al final del contexto, junto a la pregunta
        text = "\n".join([x for x in body if not x.startswith("Cálculo")] + [x for x in body if x.startswith("Cálculo")])
        extra["b_used"] = int(b_used)
        tokens = sum(calc_cost[o] if o < 0 else int(tree.opt_cost[o]) for o in opts)
        extra.update({"util": r["util"], "n": inst.n, "N": inst.N, "calc_offered": len(calc),
                      "calc_chosen": int(sum(o < 0 for o in opts))})
        # resultado de la herramienta que el LLM tiene a la vista (para verify.apply): lo que determinan las
        # líneas de cálculo que la DP eligió
        from . import tools
        chosen = {which[-o - 1] for o in opts if o < 0}
        extra["tool_answer"] = tools.shown_answer(op, q.parts, *answer, chosen) if chosen else None
        dt = time.perf_counter() - t0
        return {"method": method, "opts": opts, "text": text, "tokens": int(tokens), "time_s": dt,
                "hash": hashlib.sha1(text.encode()).hexdigest()[:16], **extra}
    if method in ("dp", "greedy"):
        u = utility(tree, q)
        inst, _ = knapsack.reduce_instance(tree, u, B)
        t1 = time.perf_counter()
        if method == "dp":
            r = knapsack.solve(inst, B, curve=curve)
            extra.update({k: r[k] for k in ("n", "N", "peak_rows", "value_bytes", "decision_bytes", "height")
                          if k in r})
            if curve:
                extra["curve_util"], extra["curve_cost"] = r["curve_util"], r["curve_cost"]
        else:
            r = baselines.greedy(inst, B)
            extra.update({"n": inst.n, "N": inst.N})
        extra["util"] = r["util"]
        extra["reduce_s"] = t1 - t0
        extra["solve_s"] = r["time_s"]
        extra["n_full"], extra["N_full"] = tree.n, tree.N
        opts = r["opts"]
        text = tree.render(opts)
        tokens = tree.cost_of(opts)
    elif method == "rag":
        r = rag.select(q, B, qvec=qvec)
        opts = r["opts"]
        text = tree.render_chunks(opts)
        tokens = r["cost"]
        u = utility(tree, q)
        extra["util"] = int(u[opts].sum())     # utilidad bajo el mismo modelo, solo como referencia
    elif method in ("full", "uniform"):
        opts = getattr(baselines, method)(tree, q)
        text = tree.render(opts)
        tokens = tree.cost_of(opts)
        u = utility(tree, q)
        extra["util"] = int(u[opts].sum())
    else:
        raise ValueError(method)
    dt = time.perf_counter() - t0
    if measure_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        extra["py_peak_bytes"] = peak
    return {"method": method, "opts": opts, "text": text, "tokens": int(tokens), "time_s": dt,
            "hash": hashlib.sha1(text.encode()).hexdigest()[:16], **extra}


LEVELS = (128, 256, 512, 1024, 2048)


def tool_answer_complete(sel, parts):
    """True si las líneas de cálculo elegidas determinan la respuesta completa (todas las partes)."""
    ta = sel.get("tool_answer")
    return ta is not None and (not isinstance(ta, dict) or len(ta) == len(parts))


def select_stepped(tree, q, tool, op, levels=LEVELS, method="dp_tool"):
    """
    Asignación de presupuesto por niveles (M3, v10): se resuelve la DP con herramienta con el presupuesto más
    chico de la lista y se sube al siguiente solo si el resultado completo de la herramienta todavía no cabe.
    Devuelve la selección del primer nivel en que cabe (con "B" y "level"), o la del último nivel si la
    herramienta no puede calcular la respuesta. Es determinista y se decide antes de llamar al LLM.
    """
    sel = None
    for k, B in enumerate(levels):
        sel = select(method, tree, q, B, tool=tool, op=op)
        sel["B"], sel["level"] = B, k
        if tool_answer_complete(sel, q.parts):
            break
    return sel
