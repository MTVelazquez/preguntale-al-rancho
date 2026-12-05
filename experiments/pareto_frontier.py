#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pareto_frontier.py  Frontera de Pareto entre recursos y calidad (M4, "trade-off between resource savings and
response quality"), sin correr el LLM: solo lee lo que ya está en results/.

Cada punto es un (método, presupuesto B) de un grupo de preguntas:
  x = tokens de prompt que recibe el LLM (media por pregunta; contexto más plantilla y pregunta)
  y = exactitud de la respuesta final a T = 0 contra la referencia exacta de pandas. En los métodos con
      herramienta es la respuesta con verificador (acc_ver): si el LLM no coincide con el resultado de la
      herramienta que tuvo a la vista, se entrega el de la herramienta. acc_llm guarda la del LLM solo.
Fuentes:
  results/budget_sweep_v10.json dp_tool y greedy_tool con B en {64, ..., 4096}; sistema v10 (raíz con línea de
                                cálculo resumida y verificador).
  results/budget_sweep_v8.json  dp y rag con B en {128, ..., 4096} (utilidad por cobertura, v8).
  results/final_eval.json       volcado completo, uniforme 1 h y greedy sin herramienta, con el B de la evaluación
                                final (3072 económicas, 2048 estrés). Los métodos que están en un barrido y en la
                                evaluación final se comparan con ese B (LLM solo) y deben coincidir.
Un punto domina a otro si usa a lo más los mismos tokens, acierta por lo menos igual y es estrictamente mejor en
una de las dos. La frontera son los puntos que nadie domina (máximos de un conjunto de puntos en el plano,
O(n log n) ordenando por tokens). Dos configuraciones con el mismo punto exacto (p. ej. dp_tool con B = 1024 y
B = 4096) se guardan como un punto con la lista de presupuestos.
Salida: results/pareto.json, figs/pareto_tokens_exactitud.png y .pdf
Uso:  uv run --no-project --with matplotlib python experiments/pareto_frontier.py
      (python3 experiments/pareto_frontier.py --no-plot escribe solo el JSON, sin matplotlib)
"""
import argparse
import collections
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")
SWEEP_TOOL, SWEEP, FINAL = "budget_sweep_v10.json", "budget_sweep_v8.json", "final_eval.json"
TOOL_METHODS, V8_METHODS = ("dp_tool", "greedy_tool"), ("dp", "rag")
SWEEP_METHODS = TOOL_METHODS + V8_METHODS
FINAL_ONLY = ("full", "uniform", "greedy")
GROUPS = (("econ", "Preguntas económicas"), ("estres", "Preguntas de estrés"))
LAS = {"econ": "las económicas", "estres": "las de estrés"}

# mismos colores por método que informe_ieee/plots_paper.py y midterm2_overleaf/plots_m2.py
COL = {"full": "#3d3d3a", "uniform": "#8f8e86", "rag": "#1baf7a", "greedy": "#eb6834", "dp": "#2a78d6",
       "greedy_tool": "#b0441a", "dp_tool": "#eda100"}
NAME = {"full": "Volcado completo", "uniform": "Uniforme 1 h", "rag": "RAG", "greedy": "Greedy sin herramienta",
        "dp": "DP sin herramienta", "greedy_tool": "Greedy con herramienta", "dp_tool": "DP con herramienta"}
INK, MUTED, GRID = "#111111", "#52514e", "#e4e3df"


# ---------------------------------------------------------------------------- dominancia
def dominates(a, b):
    """a = (tokens, exactitud) domina a b: no usa más tokens, no acierta menos y es mejor en algo."""
    return a[0] <= b[0] and a[1] >= b[1] and (a[0] < b[0] or a[1] > b[1])


def pareto_front(points):
    """
    Índices de los puntos (tokens, exactitud) que ningún otro domina. Ordena por tokens y recorre guardando la mejor
    exactitud vista: en cada grupo de tokens iguales solo pueden quedar los de exactitud máxima, y quedan si
    superan estrictamente a todo lo que usó menos tokens. Puntos idénticos quedan todos. O(n log n).
    """
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best, k = [], float("-inf"), 0
    while k < len(order):
        x = points[order[k]][0]
        same = []
        while k < len(order) and points[order[k]][0] == x:
            same.append(order[k])
            k += 1
        top = points[same[0]][1]
        if top > best:
            front += [i for i in same if points[i][1] == top]
            best = top
    return sorted(front, key=lambda i: (points[i][0], -points[i][1]))


# ---------------------------------------------------------------------------- puntos
def load(name):
    return json.load(open(os.path.join(RESULTS, name), encoding="utf8"))


def collect():
    """Puntos por grupo: dict con método, presupuestos, tokens de prompt y de contexto, exactitud y completitud."""
    fe = load(FINAL)
    sweeps = ((load(SWEEP_TOOL), SWEEP_TOOL, TOOL_METHODS), (load(SWEEP), SWEEP, V8_METHODS))
    out = {}
    for g, _ in GROUPS:
        pts = {}
        for sw, src, methods in sweeps:
            rows = collections.defaultdict(list)
            for r in sw["rows"]:
                if r["group"] == g:
                    rows[(r["method"], r["B"])].append(r)
            for m in methods:
                for b in sw["budgets"]:
                    s, R = sw["groups"][g][m][str(b)], rows[(m, b)]
                    n = len(R)
                    assert n == s["n"] and abs(sum(r["ok"] for r in R) / n - s["acc"]) < 1e-9, (src, g, m, b)
                    p = {"method": m, "budgets": [b], "n": n, "source": src,
                         "prompt_tokens": sum(r["prompt_tokens"] for r in R) / n,
                         "context_tokens": s["tok_mean"], "acc": s["acc"], "compl": s["compl"]}
                    if "acc_ver" in s:                  # con verificador: cuenta la respuesta final
                        assert abs(sum(r["ok_ver"] for r in R) / n - s["acc_ver"]) < 1e-9, (src, g, m, b)
                        p["acc_llm"], p["acc"] = s["acc"], s["acc_ver"]
                    key = (m, p["prompt_tokens"], p["acc"], p.get("acc_llm"))
                    if key in pts:                      # mismo punto con otro presupuesto (la DP ya no gasta más)
                        pts[key]["budgets"].append(b)
                    else:
                        pts[key] = p
        B, G = fe["B"][g], fe["groups"][g]
        for m in SWEEP_METHODS:                          # barrido y evaluación final dicen lo mismo con el B final
            p = next(v for v in pts.values() if v["method"] == m and B in v["budgets"])
            assert abs(p["prompt_tokens"] - G[m]["prompt_tok_mean"]) < 0.5 and \
                abs(p.get("acc_llm", p["acc"]) - G[m]["T0"]["acc_all"]) < 1e-9, (g, m, B)
        for m in FINAL_ONLY:
            v = G[m]
            pts[(m,)] = {"method": m, "budgets": [B], "n": v["n"], "source": FINAL,
                         "prompt_tokens": v["prompt_tok_mean"], "context_tokens": v["tokens_mean"],
                         "acc": v["T0"]["acc_all"], "compl": v["T0"]["compl_all"], "fits": v["fits"]}
        P = sorted(pts.values(), key=lambda p: (p["prompt_tokens"], -p["acc"], p["method"]))
        xy = [(p["prompt_tokens"], p["acc"]) for p in P]
        front = set(pareto_front(xy))
        for i, p in enumerate(P):
            p["frontier"] = i in front
            if i not in front:                           # el punto de la frontera con menos tokens que lo domina
                j = min((j for j in front if dominates(xy[j], xy[i])), key=lambda j: xy[j][0])
                p["dominated_by"] = {"method": P[j]["method"], "budgets": P[j]["budgets"]}
        out[g] = P
    return out


def summary(P):
    F = [p for p in P if p["frontier"]]
    full_acc = [p for p in F if p["acc"] == 1.0]
    first = None
    if full_acc:                                     # todos los métodos que dan ese mismo punto
        q = full_acc[0]
        same = [p for p in full_acc if p["prompt_tokens"] == q["prompt_tokens"]]
        first = {"method": q["method"], "methods": [p["method"] for p in same], "budgets": q["budgets"],
                 "prompt_tokens": q["prompt_tokens"]}
    return {"frontier": [{k: p[k] for k in ("method", "budgets", "prompt_tokens", "acc", "acc_llm") if k in p}
                         for p in F],
            "min_tokens_full_accuracy": first,
            "best_by_method": {m: max((p for p in P if p["method"] == m), key=lambda p: (p["acc"], -p["prompt_tokens"]))
                               ["acc"] for m in COL}}


def tool_twins(P):
    """Presupuestos en los que DP y greedy con herramienta dan exactamente el mismo punto."""
    def at(m):
        return {b: (p["prompt_tokens"], p["acc"]) for p in P if p["method"] == m for b in p["budgets"]}
    d, gr = at("dp_tool"), at("greedy_tool")
    return sorted(b for b in d if gr.get(b) == d[b]), sorted(d)


def methods_name(methods):
    if set(methods) == set(TOOL_METHODS):
        return "DP y greedy con herramienta"
    return " y ".join(NAME[m] for m in methods)


def fmt_long(v):
    return "%.2f millones" % (v / 1e6) if v >= 1e6 else "%d mil" % round(v / 1e3) if v >= 1e3 else "%d" % round(v)


def pct(a):
    return "%g %%" % round(100 * a, 1)


def captions(data):
    """Título, subtítulo y pie con las cifras sacadas de los datos."""
    firsts = [summary(data[g])["min_tokens_full_accuracy"] for g, _ in GROUPS]
    cap = 100 * (math.floor(max(f["prompt_tokens"] for f in firsts) / 100) + 1)
    title = "Con menos de %d tokens de prompt el contexto con herramienta llega a 100 %% de exactitud" % cap
    # rango de B de cada barrido, para la explicación de las líneas de color
    rng = {}
    for g, _ in GROUPS:
        for p in data[g]:
            if p["method"] in SWEEP_METHODS:
                lo, hi = rng.get(p["method"] in TOOL_METHODS, (math.inf, 0))
                rng[p["method"] in TOOL_METHODS] = (min(lo, *p["budgets"]), max(hi, *p["budgets"]))
    twins = []
    for g, _ in GROUPS:
        same, all_b = tool_twins(data[g])
        if same == all_b:
            twins.append("con todo B en %s" % LAS[g])
        elif same and same == all_b[:len(same)]:
            twins.append("hasta B = %d en %s" % (same[-1], LAS[g]))
        elif same:
            twins.append("con B = %s en %s" % (", ".join(map(str, same)), LAS[g]))
    sub = ("Línea negra: frontera de Pareto (ningún punto usa menos tokens y acierta más). Puntos claros: dominados.\n"
           "Cada línea de color sube el presupuesto B: de %d a %d con herramienta y de %d a %d sin ella.\n"
           "Círculo: DP. Rombo: greedy. Con herramienta los dos dan el mismo punto %s."
           % (*rng[True], *rng[False], " y ".join(twins)))
    # dónde el LLM solo acierta distinto que la respuesta final con verificador
    diff = collections.defaultdict(list)
    for g, _ in GROUPS:
        for p in data[g]:
            if "acc_llm" in p and p["acc_llm"] != p["acc"]:
                diff[(p["method"], tuple(p["budgets"]))].append("%s en %s" % (pct(p["acc_llm"]), LAS[g]))
    ver = ("Con herramienta la exactitud es la de la respuesta final con verificador; el LLM solo acierta lo mismo"
           + (" salvo " + "; ".join("%s con B = %s (%s)" % ({"dp_tool": "DP", "greedy_tool": "greedy"}[m],
                                                           ", ".join(map(str, b)), ", ".join(v))
                                     for (m, b), v in sorted(diff.items())) if diff else "") + ".")
    tail = [p["prompt_tokens"] for g, _ in GROUPS for p in data[g] if p["method"] in ("full", "uniform")]
    fe = {p["method"]: p for p in data["econ"]}
    foot = ("Fuente: AGC 2019 (Wageningen). Qwen3-1.7B 4 bits a T = 0 contra referencias exactas de pandas "
            "(results/%s, %s y %s).\n%s\nEl eje x está cortado: volcado completo y uniforme 1 h mandan entre %s y %s "
            "de tokens.\nLo que no cabe en la ventana de %s tokens cuenta como error (en las económicas cabe el %s y "
            "el %s)." % (SWEEP_TOOL, SWEEP, FINAL, ver, fmt_long(min(tail)), fmt_long(max(tail)),
                         fmt_long(load(FINAL)["ctx_max"]), pct(fe["full"]["fits"]), pct(fe["uniform"]["fits"])))
    return title, sub, foot


# ---------------------------------------------------------------------------- figura
def fmt_tokens(v, _pos=None):
    if v >= 1e6:
        return "%.2f M" % (v / 1e6)
    if v >= 1e3:
        return "%d mil" % round(v / 1e3)
    return "%g" % v


def plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 17, "axes.labelsize": 18, "axes.titlesize": 20,
        "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 1.0,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0, "pdf.fonttype": 42,
    })
    # eje x cortado: a la izquierda los métodos que eligen contexto (B de 64 a 4096), a la derecha los que mandan
    # todo o casi todo (volcado y uniforme), que están 2 a 4 órdenes de magnitud más lejos
    MAIN_X, MAIN_TICKS = (160, 6500), [200, 300, 500, 1000, 2000, 5000]
    TAIL_X = {"econ": (1.2e5, 8e6), "estres": (6e3, 2.5e5)}
    # etiquetas directas: (método, presupuesto ancla o None, desplazamiento en puntos, ha, va, texto o None)
    LABELS = {
        "econ": [("dp_tool", 4096, (14, 9), "left", "bottom", "DP y greedy con herramienta"),
                 ("dp", 512, (0, 14), "center", "bottom", None),
                 ("rag", 512, (0, -14), "center", "top", None),
                 ("greedy", None, (0, 16), "center", "bottom", "Greedy sin\nherramienta"),
                 ("full", None, (10, 16), "right", "bottom", "Volcado\ncompleto"),
                 ("uniform", None, (-8, -16), "left", "top", "Uniforme\n1 h")],
        "estres": [("dp_tool", 4096, (14, 9), "left", "bottom", "DP y greedy con herramienta"),
                   ("dp", 1024, (0, 12), "center", "bottom", None),
                   ("greedy", None, (20, -16), "center", "top", None),
                   ("rag", 2048, (0, 12), "center", "bottom", None),
                   ("full", None, (10, 16), "right", "bottom", "Volcado\ncompleto"),
                   ("uniform", None, (-8, 16), "left", "bottom", "Uniforme\n1 h")],
    }
    fig = plt.figure(figsize=(18, 8))
    outer = fig.add_gridspec(1, 2, wspace=0.10)
    for k, (g, title) in enumerate(GROUPS):
        inner = outer[k].subgridspec(1, 2, width_ratios=[5, 1.9], wspace=0.05)
        ax, axt = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        P = data[g]
        F = [p for p in P if p["frontier"]]
        xs, ys = [p["prompt_tokens"] for p in F], [100 * p["acc"] for p in F]
        for a, (x0, x1) in ((ax, MAIN_X), (axt, TAIL_X[g])):
            # trayectoria de cada método al subir el presupuesto, atenuada
            for m in SWEEP_METHODS if a is ax else ():
                Q = sorted((p for p in P if p["method"] == m), key=lambda p: min(p["budgets"]))
                a.plot([p["prompt_tokens"] for p in Q], [100 * p["acc"] for p in Q], "-", color=COL[m], lw=1.6,
                       alpha=0.35, zorder=2)
            # dp_tool como círculo grande y greedy_tool como rombo encima: si coinciden se ven los dos
            for p in sorted((p for p in P if (p["method"] in ("full", "uniform")) == (a is axt)),
                            key=lambda p: p["method"] == "greedy_tool"):
                on, gt = p["frontier"], p["method"] == "greedy_tool"
                a.scatter([p["prompt_tokens"]], [100 * p["acc"]], s=(95 if gt else 230) if on else (45 if gt else 80),
                          marker="D" if gt else "o", color=COL[p["method"]], alpha=1.0 if on else 0.35,
                          edgecolor=INK if on else "white", linewidth=1.3 if on else 0.6, zorder=4 if on else 3)
            # frontera escalonada: la mejor exactitud que se logra con a lo más x tokens
            a.step(xs + [x1], ys + [ys[-1]], where="post", color=INK, lw=2.6, zorder=3.5)
            a.set_xscale("log")
            a.set_xlim(x0, x1)
            a.set_ylim(-6, 121)
            a.grid(True, color=GRID, lw=0.8)
            a.set_axisbelow(True)
            a.spines["top"].set_visible(False)
        ax.xaxis.set_major_locator(FixedLocator(MAIN_TICKS))
        tail_pts = sorted((p["prompt_tokens"] for p in P if p["method"] in ("uniform", "full")))
        axt.xaxis.set_major_locator(FixedLocator(tail_pts))           # marcas justo en el volcado y el uniforme
        for a in (ax, axt):
            a.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
            a.xaxis.set_minor_locator(NullLocator())
            a.xaxis.set_minor_formatter(NullFormatter())
        ax.spines["right"].set_visible(False)
        axt.spines["left"].set_visible(False)
        axt.tick_params(axis="y", left=False, labelleft=False)
        axt.tick_params(axis="x", labelsize=14)
        axt.grid(False, axis="x")
        for a, xpos in ((ax, 1), (axt, 0)):                           # marcas de corte del eje x
            a.plot([xpos - 0.012 * (1 if a is ax else 4), xpos + 0.012 * (1 if a is ax else 4)], [-0.025, 0.025],
                   transform=a.transAxes, color=MUTED, lw=1.2, clip_on=False)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"] if k == 0 else [])
        if k == 0:
            ax.set_ylabel("exactitud de la respuesta")
        ax.set_title("%s (%d)" % (title, P[0]["n"]), loc="left", pad=14)
        ax.set_xlabel("tokens de prompt por pregunta (media, escala log)")
        axt.set_xlabel("eje cortado", color=MUTED, fontsize=14)
        # etiquetas directas
        for m, b, (dx, dy), ha, va, text in LABELS[g]:
            p = next(p for p in P if p["method"] == m and (b is None or b in p["budgets"]))
            a = axt if m in ("full", "uniform") else ax
            a.annotate(text or NAME[m], (p["prompt_tokens"], 100 * p["acc"]), xytext=(dx, dy),
                       textcoords="offset points", ha=ha, va=va, fontsize=14 if a is axt else 15, color=COL[m],
                       fontweight="bold" if m in ("dp_tool", "greedy_tool") else "normal", zorder=6)
        # el primer punto de la frontera con 100 %
        s = summary(P)["min_tokens_full_accuracy"]
        ax.annotate("100 %% con %d tokens\n%s\nB = %d" % (round(s["prompt_tokens"]), methods_name(s["methods"]),
                                                         min(s["budgets"])),
                    (s["prompt_tokens"], 100), xytext=(0.97, 0.76), textcoords="axes fraction", ha="right", va="top",
                    fontsize=15, color=INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=1.1, shrinkA=2, shrinkB=9))
    title, sub, foot = captions(data)
    fig.suptitle(title, x=0.075, ha="left", y=1.097, fontsize=24, fontweight="bold")
    fig.text(0.075, 1.022, sub, ha="left", va="top", fontsize=15, color=MUTED)
    fig.text(0.075, -0.035, foot, ha="left", va="top", fontsize=13, color=MUTED, linespacing=1.4)
    os.makedirs(FIGS, exist_ok=True)
    for ext, kw in (("png", {"dpi": 220}), ("pdf", {})):
        fig.savefig(os.path.join(FIGS, "pareto_tokens_exactitud." + ext), bbox_inches="tight", **kw)
    print("escritas figs/pareto_tokens_exactitud.png y .pdf")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    data = collect()
    res = {"sources": [SWEEP_TOOL, SWEEP, FINAL], "x": "prompt_tokens (media por pregunta)",
           "y": "acc: respuesta final (Qwen3-1.7B, T = 0; con herramienta, con verificador). acc_llm: el LLM solo",
           "groups": {g: {"points": data[g], **summary(data[g])} for g, _ in GROUPS}}
    json.dump(res, open(os.path.join(RESULTS, "pareto.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    for g, title in GROUPS:
        print(title)
        for p in data[g]:
            print("  %-3s %-12s B=%-22s %9.1f tok  %5.1f %%%s%s" % (
                "*" if p["frontier"] else "", p["method"], ",".join(map(str, p["budgets"])), p["prompt_tokens"],
                100 * p["acc"], " (LLM solo %.1f %%)" % (100 * p["acc_llm"]) if "acc_llm" in p else "",
                "" if p["frontier"] else "   dominado por %s B=%s" % (
                    p["dominated_by"]["method"], ",".join(map(str, p["dominated_by"]["budgets"])))))
    print("escrito results/pareto.json")
    if not a.no_plot:
        plot(data)


if __name__ == "__main__":
    main()
