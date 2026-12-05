# -*- coding: utf-8 -*-
"""
Verificador de la respuesta (M3, preservación de calidad).

Con la opción de herramienta, la línea de cálculo de la raíz ya trae la respuesta exacta. El modelo de 1.7B a
veces no la copia: recalcula con los datos del contexto, repite el último día que ve o devuelve una abreviatura
de la pregunta ("Ref." en vez de "Reference"). El verificador compara la respuesta del LLM con el resultado de la
herramienta que el LLM tuvo a la vista. Si coinciden, la respuesta queda verificada. Si no, se entrega el
resultado de la herramienta y la respuesta se marca como corregida. Es determinista y no gasta tokens.

Solo actúa sobre lo que determinan las líneas de cálculo que la DP eligió (pipeline.select lo devuelve en
"tool_answer"): la línea de la raíz trae la respuesta completa y la de un nodo, el valor de su parte. Si esas
líneas no cupieron en el presupuesto, no hay contra qué comparar y la respuesta del LLM pasa tal cual: el
verificador no le da al sistema información que el presupuesto dejó fuera.

La respuesta final es correcta siempre que el marco de la pregunta lo sea. Si el analizador entendió otra
pregunta, el verificador confirma la respuesta a esa otra pregunta.
"""
from .tools import _num

SIN_CALCULO, IGUAL, CORREGIDA = "sin_calculo", "igual", "corregida"


def _same(pred, exp):
    """¿pred es exp tal como lo muestra la línea de cálculo? Los números se comparan con el redondeo de la línea."""
    if pred is None or exp is None:
        return False
    if isinstance(exp, str):
        return str(pred).strip().lower() == exp.lower()
    try:
        return float(_num(float(pred))) == float(exp)
    except (TypeError, ValueError):
        return False


def consistent(pred, exp):
    """¿La respuesta del LLM coincide con el resultado de la herramienta? exp con el formato de tool_answer."""
    if isinstance(exp, dict):
        return isinstance(pred, dict) and all(_same(pred.get(k), v) for k, v in exp.items())
    return _same(pred, exp)


def apply(pred, exp):
    """
    Devuelve (respuesta final, estado). exp es el resultado de la herramienta que estuvo en el contexto
    (None si la línea de la raíz no se eligió). Estado: sin_calculo, igual o corregida.
    """
    if exp is None or (isinstance(exp, dict) and not exp):
        return pred, SIN_CALCULO
    if consistent(pred, exp):
        return pred, IGUAL
    if isinstance(exp, dict):
        final = dict(pred) if isinstance(pred, dict) else {}
        final.update(exp)
        return final, CORREGIDA
    return exp, CORREGIDA
