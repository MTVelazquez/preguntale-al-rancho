# -*- coding: utf-8 -*-
"""
grafo.py  Grafo de dependencias de fuentes y productos del dominio granja (docs/diseno_granja.md, sección 7).

Sin networkx: el grafo y sus algoritmos están aquí.

Nodos. Cada fuente, índice, modelo y variable de campo es un nodo con:
  tipo            fuente, indice, modelo o campo
  nombre          cómo se escribe en una respuesta
  confiabilidad   número entre 0 y 1 o None si no hay cifra medida
  medida          qué mide esa cifra (exactitud, F1, AUC, Spearman, acierto dentro de una tolerancia)
  ciega           True si la cifra salió de una prueba ciega, False si no, None si no hay cifra
  descripcion     una línea

Aristas. Hay dos tipos y solo el primero forma el grafo dirigido acíclico:
  «depende de»       el producto necesita ese insumo para calcularse
  «verificado por»   una pareja producto–campo de la validación, con su veredicto (confirma o no)

Algoritmos:
  orden_topologico   Kahn, O(V + E). Si sobran nodos hay un ciclo y se levanta Ciclo con el ciclo encontrado.
  ancestros, plan    Qué hay que calcular para un producto y solo eso, en orden.
  niveles            Capas por camino más largo: los nodos de un nivel no dependen entre sí y se calculan en paralelo.
  eslabon_debil      Programación dinámica en orden topológico: el mínimo de confiabilidad sobre el nodo y sus
                     ancestros, con el camino que pasa por él. Los nodos sin cifra no cuentan.
  procedencia        «sale de: Sentinel-2 → NDVI → cobertura calibrada → balance hídrico».
  explicar           Cadena, eslabón más débil y qué eslabones no confirma el campo.

Cuidado con el eslabón más débil: las cifras son de medidas distintas (una exactitud no es un Spearman). El mínimo
sirve para ordenar y para avisar, no es una probabilidad. Por eso cada cifra viaja con su medida y con si es ciega.

Grafo base. GRAFO_BASE es un diccionario declarativo con las fuentes, índices y modelos del rancho ficticio
(granja/rancho_ficticio.py). No trae cifras de confiabilidad. Si existe granja/catalogo_modelos.json, sus cifras
mandan y sus entradas se suman como dependencias.

Dos decisiones del grafo base. La fecha de corte no cuelga de la etapa: las dos salen de los grados-día desde la
siembra. Y la pareja de la cobertura calibrada contra la foto cenital va marcada como derivada: no es una pareja más
de la validación, es la del NDVI, porque la calibración es una recta creciente y el Spearman no cambia.

Uso:  .venv/bin/python -m granja.grafo            (imprime el grafo base y explica cada producto)
"""
import json
import os
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_CATALOGO = os.path.join(ROOT, "granja", "catalogo_modelos.json")

TIPOS = ("fuente", "indice", "modelo", "campo")
CONFIRMADO, NO_CONFIRMADO, SIN_PAREJA = "confirmado", "no_confirmado", "sin_pareja"


class Ciclo(ValueError):
    """
    El grafo de dependencias tiene un ciclo. self.ciclo lo trae como lista de nodos en el sentido insumo → producto:
    cada nodo depende del anterior y el primero depende del último.
    """

    def __init__(self, ciclo):
        self.ciclo = list(ciclo)
        super().__init__("dependencia circular: " + " → ".join(map(str, self.ciclo + self.ciclo[:1])))


class Grafo:
    """Grafo dirigido de dependencias con aristas aparte de verificación en campo."""

    def __init__(self):
        self.nodos = {}      # id → atributos
        self.dep = {}        # id → [nodos de los que depende]
        self.usa = {}        # id → [nodos que dependen de él]
        self.verif = {}      # id del producto → [parejas «verificado por»]

    # -- construcción --------------------------------------------------------
    def agrega_nodo(self, nodo, tipo, nombre=None, confiabilidad=None, medida=None, ciega=None, descripcion=""):
        if nodo in self.nodos:
            raise ValueError("nodo repetido: %s" % nodo)
        if tipo not in TIPOS:
            raise ValueError("tipo desconocido en %s: %s" % (nodo, tipo))
        if confiabilidad is not None:
            confiabilidad = float(confiabilidad)
            if not 0.0 <= confiabilidad <= 1.0:
                raise ValueError("la confiabilidad de %s debe estar entre 0 y 1 o ser None" % nodo)
        self.nodos[nodo] = {"tipo": tipo, "nombre": nombre or str(nodo), "confiabilidad": confiabilidad,
                            "medida": medida, "ciega": ciega, "descripcion": descripcion}
        self.dep[nodo], self.usa[nodo], self.verif[nodo] = [], [], []

    def agrega_dependencia(self, nodo, de):
        """nodo depende de `de`. No revisa ciclos: eso lo hace orden_topologico()."""
        for v in (nodo, de):
            if v not in self.nodos:
                raise KeyError("nodo desconocido: %s" % v)
        if de not in self.dep[nodo]:
            self.dep[nodo].append(de)
            self.usa[de].append(nodo)

    def agrega_verificacion(self, producto, campo, confirma, columna=None, valor=None, medida=None, derivada=False):
        """Arista «verificado por»: el producto se comparó con la variable de campo y el veredicto fue confirma."""
        for v in (producto, campo):
            if v not in self.nodos:
                raise KeyError("nodo desconocido: %s" % v)
        self.verif[producto].append({"campo": campo, "columna": columna or producto, "confirma": bool(confirma),
                                     "valor": valor, "medida": medida, "derivada": bool(derivada)})

    @classmethod
    def desde_dict(cls, d):
        """
        Construye el grafo desde un diccionario declarativo y comprueba que no tenga ciclos:
          {"nodos": {id: {"tipo": ..., "nombre": ..., "confiabilidad": ..., "medida": ..., "ciega": ...,
                          "descripcion": ..., "depende_de": [ids]}},
           "verificaciones": [{"producto": id, "campo": id, "confirma": bool, "columna": ..., "valor": ..., "medida": ...}]}
        """
        g = cls()
        for nodo, a in d["nodos"].items():
            g.agrega_nodo(nodo, a["tipo"], a.get("nombre"), a.get("confiabilidad"), a.get("medida"), a.get("ciega"),
                          a.get("descripcion", ""))
        for nodo, a in d["nodos"].items():
            for de in a.get("depende_de", ()):
                g.agrega_dependencia(nodo, de)
        for v in d.get("verificaciones", ()):
            g.agrega_verificacion(v["producto"], v["campo"], v["confirma"], v.get("columna"), v.get("valor"),
                                  v.get("medida"), v.get("derivada", False))
        g.orden_topologico()
        return g

    def a_dict(self):
        return {"nodos": {n: dict(a, depende_de=list(self.dep[n])) for n, a in self.nodos.items()},
                "verificaciones": [dict(v, producto=n) for n in self.nodos for v in self.verif[n]]}

    def aristas(self):
        """Lista de (origen, destino, tipo): «depende_de» va del producto al insumo y «verificado_por» al campo."""
        return ([(n, d, "depende_de") for n in self.nodos for d in self.dep[n]] +
                [(n, v["campo"], "verificado_por") for n in self.nodos for v in self.verif[n]])

    # -- orden topológico y ciclos ------------------------------------------
    def orden_topologico(self, nodos=None):
        """
        Algoritmo de Kahn sobre «depende de»: primero los insumos y después lo que depende de ellos. Con nodos se
        ordena solo ese subconjunto (subgrafo inducido). Desempate: el orden en que se declararon los nodos.
        Levanta Ciclo si hay una dependencia circular.
        """
        dentro = self.nodos.keys() if nodos is None else set(nodos)
        faltan = {v: sum(1 for d in self.dep[v] if d in dentro) for v in self.nodos if v in dentro}
        cola = deque(v for v, k in faltan.items() if k == 0)
        orden = []
        while cola:
            v = cola.popleft()
            orden.append(v)
            for u in self.usa[v]:
                if u in faltan:
                    faltan[u] -= 1
                    if faltan[u] == 0:
                        cola.append(u)
        if len(orden) < len(faltan):
            raise Ciclo(self._un_ciclo({v for v, k in faltan.items() if k > 0}))
        return orden

    def _un_ciclo(self, resto):
        """Entre los nodos que Kahn no pudo sacar, cada uno depende de otro del resto: caminar hasta repetir."""
        v = next(v for v in self.nodos if v in resto)
        visto, camino = {}, []
        while v not in visto:
            visto[v] = len(camino)
            camino.append(v)
            v = next(d for d in self.dep[v] if d in resto)
        return list(reversed(camino[visto[v]:]))                     # en el sentido insumo → producto

    def ciclo(self):
        """Un ciclo de dependencias como lista de nodos, o None si el grafo es acíclico."""
        try:
            self.orden_topologico()
        except Ciclo as e:
            return e.ciclo
        return None

    # -- alcance -------------------------------------------------------------
    def _alcance(self, nodo, vecinos):
        if nodo not in self.nodos:
            raise KeyError("nodo desconocido: %s" % nodo)
        visto, pila = set(), [nodo]
        while pila:
            for u in vecinos[pila.pop()]:
                if u not in visto:
                    visto.add(u)
                    pila.append(u)
        return visto

    def ancestros(self, nodo):
        """Todo de lo que depende el nodo, directa o indirectamente (sin el nodo)."""
        return self._alcance(nodo, self.dep)

    def descendientes(self, nodo):
        """Todo lo que se cae si falla el nodo (sin el nodo)."""
        return self._alcance(nodo, self.usa)

    def plan(self, *objetivos):
        """Lo que hay que calcular para los objetivos y solo eso, en orden topológico. Los objetivos van incluidos."""
        necesarios = set(objetivos)
        for o in objetivos:
            necesarios |= self.ancestros(o)
        return self.orden_topologico(necesarios)

    def fuentes(self, nodo):
        """Los ancestros que no dependen de nada (o el propio nodo si es raíz), en el orden en que se declararon."""
        a = self.ancestros(nodo) | {nodo}
        return [v for v in self.nodos if v in a and not self.dep[v]]

    def niveles(self, *objetivos):
        """
        Capas para calcular en paralelo. El nivel de un nodo es 0 si no depende de nada y, si no, 1 + el mayor nivel
        de sus insumos (camino más largo desde una raíz). Dos nodos del mismo nivel nunca dependen uno del otro.
        Con objetivos, solo sus cadenas. Devuelve una lista de listas.
        """
        orden = self.plan(*objetivos) if objetivos else self.orden_topologico()
        nivel = {}
        for v in orden:
            nivel[v] = 1 + max((nivel[d] for d in self.dep[v]), default=-1)
        capas = [[] for _ in range(1 + max(nivel.values(), default=-1))]
        for v in orden:
            capas[nivel[v]].append(v)
        return capas

    # -- confiabilidad y procedencia ----------------------------------------
    def eslabon_debil(self, nodo):
        """
        Confiabilidad del nodo como el eslabón más débil de su cadena: el mínimo sobre el nodo y sus ancestros,
        sin contar los que no tienen cifra. Devuelve un diccionario:
          nodo     el eslabón más débil (None si nadie en la cadena tiene cifra)
          valor    su confiabilidad (None en ese caso)
          medida, ciega   las del eslabón
          camino   lista de nodos de una fuente al nodo pedido que pasa por el eslabón
        Empate: gana el eslabón más cercano a las fuentes en el orden topológico.
        """
        orden = self.plan(nodo)
        pos = {v: i for i, v in enumerate(orden)}
        mejor, por = {}, {}            # mejor[v] = (valor, posición del eslabón, eslabón); por[v] = insumo por el que llega
        for v in orden:
            c = self.nodos[v]["confiabilidad"]
            mejor[v], por[v] = ((c, pos[v], v) if c is not None else None), None
            for d in self.dep[v]:
                if mejor[d] is not None and (mejor[v] is None or mejor[d][:2] < mejor[v][:2]):
                    mejor[v], por[v] = mejor[d], d
        if mejor[nodo] is None:
            return {"nodo": None, "valor": None, "medida": None, "ciega": None, "camino": self._cadena_larga(nodo)}
        valor, _, debil = mejor[nodo]
        abajo, v = [nodo], nodo
        while por[v] is not None:                                    # del nodo pedido hacia el eslabón
            v = por[v]
            abajo.append(v)
        a = self.nodos[debil]
        return {"nodo": debil, "valor": valor, "medida": a["medida"], "ciega": a["ciega"],
                "camino": self._cadena_larga(debil)[:-1] + abajo[::-1]}

    def confiabilidad(self, nodo):
        """Solo el número del eslabón más débil (o None)."""
        return self.eslabon_debil(nodo)["valor"]

    def _cadena_larga(self, nodo):
        """El camino más largo de una fuente al nodo."""
        largo, por = {}, {}
        for v in self.plan(nodo):
            largo[v], por[v] = 0, None
            for d in self.dep[v]:
                if largo[d] + 1 > largo[v]:
                    largo[v], por[v] = largo[d] + 1, d
        camino, v = [nodo], nodo
        while por[v] is not None:
            v = por[v]
            camino.append(v)
        return camino[::-1]

    def cadenas(self, nodo):
        """
        Una cadena por fuente: el camino más largo de cada fuente al nodo. La más larga va primero. Entre caminos
        igual de largos gana el que sigue las dependencias en el orden en que se declararon.
        """
        sub = self.plan(nodo)
        dentro = set(sub)
        turno, pila = {}, [nodo]                                     # recorrido en profundidad desde el nodo
        while pila:
            v = pila.pop()
            if v not in turno:
                turno[v] = len(turno)
                pila.extend(reversed(self.dep[v]))
        largo, sig = {nodo: 0}, {nodo: None}
        for v in reversed(sub):                                      # del nodo hacia las fuentes
            if v != nodo:
                l, _, sig[v] = max((largo[u] + 1, -turno[u], u) for u in self.usa[v] if u in dentro)
                largo[v] = l
        res = []
        for f in self.fuentes(nodo):
            camino, v = [f], f
            while sig[v] is not None:
                v = sig[v]
                camino.append(v)
            res.append(camino)
        return sorted(res, key=lambda c: -len(c))

    def procedencia(self, nodo):
        """Texto con una cadena por fuente: «sale de: Sentinel-2 → NDVI → cobertura calibrada → balance hídrico; ...»."""
        nombre = lambda v: self.nodos[v]["nombre"]                   # noqa: E731
        cadenas = self.cadenas(nodo)
        if cadenas == [[nodo]]:
            return "es una fuente: no sale de nada más"
        return "sale de: " + "; ".join(" → ".join(nombre(v) for v in c) for c in cadenas)

    # -- verificación en campo ----------------------------------------------
    def estado_campo(self, nodo):
        """
        Qué dijo el campo de un nodo según sus aristas «verificado por»:
          confirmado      al menos una pareja se confirmó
          no_confirmado   tiene parejas y ninguna se confirmó
          sin_pareja      nadie lo comparó con el campo
        También devuelve las variables de campo que lo confirman y las que no.
        """
        v = self.verif[nodo]
        si = [p["campo"] for p in v if p["confirma"]]
        no = [p["campo"] for p in v if not p["confirma"] and p["campo"] not in si]
        estado = CONFIRMADO if si else NO_CONFIRMADO if v else SIN_PAREJA
        return {"estado": estado, "confirma": _unicos(si), "no_confirma": _unicos(no)}

    def veredicto(self, producto, campo):
        """
        Veredicto de la pareja producto–variable de campo: True si alguna de sus parejas se confirmó, False si las
        hay y ninguna se confirmó, None si nadie comparó esas dos cosas.
        """
        v = [p["confirma"] for p in self.verif[producto] if p["campo"] == campo]
        return any(v) if v else None

    def explicar(self, producto):
        """
        Todo lo que una respuesta puede decir de dónde salió un producto. Devuelve un diccionario:
          producto, nombre, tipo, descripcion
          cadena                  lo que hay que calcular, en orden topológico (termina en el producto)
          niveles                 la misma cadena por capas que se pueden calcular en paralelo
          fuentes                 las raíces de la cadena
          procedencia             texto «sale de: ...»
          confiabilidad           la del eslabón más débil (None si no hay cifra en la cadena)
          eslabon_debil           {nodo, nombre, valor, medida, ciega, camino}
          cifras_no_ciegas        eslabones con cifra que no salió de una prueba ciega
          sin_cifra               modelos de la cadena sin cifra entre 0 y 1
          campo                   {eslabón: {estado, confirma, no_confirma}} para índices y modelos
          no_confirmados          eslabones con parejas de campo y ninguna confirmada
          sin_pareja              eslabones que nadie comparó con el campo
          algun_eslabon_sin_confirmar   True si hay alguno en las dos listas anteriores
          texto                   lo mismo en unas frases
        """
        if producto not in self.nodos:
            raise KeyError("producto desconocido: %s" % producto)
        nombre = lambda v: self.nodos[v]["nombre"]                   # noqa: E731
        cadena = self.plan(producto)
        debil = self.eslabon_debil(producto)
        debil["nombre"] = nombre(debil["nodo"]) if debil["nodo"] is not None else None
        campo = {v: self.estado_campo(v) for v in cadena if self.nodos[v]["tipo"] in ("indice", "modelo")}
        no_conf = [v for v, e in campo.items() if e["estado"] == NO_CONFIRMADO]
        sin_par = [v for v, e in campo.items() if e["estado"] == SIN_PAREJA]
        con_cifra = [v for v in cadena if self.nodos[v]["confiabilidad"] is not None]
        a = self.nodos[producto]
        proc = self.procedencia(producto)
        if debil["nodo"] is None:
            t2 = "Ningún eslabón tiene una cifra de confiabilidad entre 0 y 1."
        else:
            t2 = "Eslabón más débil: %s, %s (%s, %s)." % (
                debil["nombre"], _num(debil["valor"]), debil["medida"] or "sin medida anotada",
                "cifra ciega" if debil["ciega"] else "cifra no ciega")
        confirmados = [v for v, e in campo.items() if e["estado"] == CONFIRMADO]
        partes = []
        if confirmados:
            partes.append("El campo confirma: %s." % _lista(map(nombre, confirmados)))
        if no_conf:
            partes.append("El campo no confirma: %s." % _lista(map(nombre, no_conf)))
        if sin_par:
            partes.append("Sin comparar con el campo: %s." % _lista(map(nombre, sin_par)))
        t3 = " ".join(partes) if partes else "La cadena no tiene eslabones que comparar con el campo."
        return {
            "producto": producto, "nombre": a["nombre"], "tipo": a["tipo"], "descripcion": a["descripcion"],
            "cadena": cadena, "niveles": self.niveles(producto), "fuentes": self.fuentes(producto),
            "procedencia": proc, "confiabilidad": debil["valor"], "eslabon_debil": debil,
            "cifras_no_ciegas": [v for v in con_cifra if not self.nodos[v]["ciega"]],
            "sin_cifra": [v for v in cadena if self.nodos[v]["tipo"] == "modelo" and v not in con_cifra],
            "campo": campo, "no_confirmados": no_conf, "sin_pareja": sin_par,
            "algun_eslabon_sin_confirmar": bool(no_conf or sin_par),
            "texto": "%s. %s. %s %s" % (_mayuscula(a["nombre"]), _mayuscula(proc), t2, t3),
        }


def _unicos(xs):
    return list(dict.fromkeys(xs))


def _num(x):
    """Hasta 4 decimales y al menos 2: 0.61, 0.5, 1.00."""
    t = "%.4f" % x
    while t.endswith("0") and len(t.split(".")[1]) > 2:
        t = t[:-1]
    return t


def _lista(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " y " + xs[-1]


def _mayuscula(s):
    return s[:1].upper() + s[1:]


# ---------------------------------------------------------------------------
# grafo base del dominio (declarativo). Los modelos se llaman igual que en granja/catalogo_modelos.json y en la
# columna «modelo» de sus salidas.
# ---------------------------------------------------------------------------

# Grafo base del rancho ficticio: las mismas fuentes, índices y modelos, sin cifras de confiabilidad. El rancho
# ficticio no tiene modelos medidos, así que ningún nodo trae confiabilidad y ninguna pareja trae valor.
GRAFO_BASE = {'nodos': {'sentinel2': {'tipo': 'fuente', 'nombre': 'Sentinel-2', 'descripcion': 'Óptico a 10 m, por escena'},
           'sentinel1': {'tipo': 'fuente', 'nombre': 'Sentinel-1', 'descripcion': 'Radar, por pasada'},
           'landsat': {'tipo': 'fuente', 'nombre': 'Landsat', 'descripcion': 'Térmico'},
           'clima': {'tipo': 'fuente', 'nombre': 'clima diario', 'descripcion': 'Estación del rancho, diaria'},
           'elevacion': {'tipo': 'fuente',
                         'nombre': 'modelo de elevación',
                         'descripcion': 'Modelo de elevación del terreno'},
           'bitacora': {'tipo': 'fuente',
                        'nombre': 'bitácora',
                        'descripcion': 'Siembra, riegos y rendimiento por sector'},
           'encuesta': {'tipo': 'fuente',
                        'nombre': 'encuesta de campo',
                        'descripcion': 'Visitas de campo en las estaciones de muestreo'},
           'fotos': {'tipo': 'fuente', 'nombre': 'fotos de campo', 'descripcion': 'Fotos de las visitas de campo'},
           'ndvi': {'tipo': 'indice', 'depende_de': ['sentinel2'], 'nombre': 'NDVI', 'descripcion': 'Verdor'},
           'ndre': {'tipo': 'indice', 'depende_de': ['sentinel2'], 'nombre': 'NDRE', 'descripcion': 'Clorofila'},
           'ndmi': {'tipo': 'indice',
                    'depende_de': ['sentinel2'],
                    'nombre': 'NDMI',
                    'descripcion': 'Agua en la hoja'},
           'cire': {'tipo': 'indice',
                    'depende_de': ['sentinel2'],
                    'nombre': 'CIre',
                    'descripcion': 'Clorofila en el borde rojo'},
           'msi': {'tipo': 'indice',
                   'depende_de': ['sentinel2'],
                   'nombre': 'MSI',
                   'descripcion': 'Estrés de humedad'},
           'savi': {'tipo': 'indice',
                    'depende_de': ['sentinel2'],
                    'nombre': 'SAVI',
                    'descripcion': 'Verdor corregido por suelo'},
           'evi': {'tipo': 'indice', 'depende_de': ['sentinel2'], 'nombre': 'EVI', 'descripcion': 'Verdor mejorado'},
           'retrodispersion': {'tipo': 'indice',
                               'nombre': 'retrodispersión del radar',
                               'depende_de': ['sentinel1'],
                               'descripcion': 'VV y VH en decibeles por lote'},
           'lst': {'tipo': 'indice',
                   'nombre': 'temperatura de superficie',
                   'depende_de': ['landsat'],
                   'descripcion': 'Térmico de Landsat'},
           'grados_dia': {'tipo': 'indice',
                          'nombre': 'grados-día',
                          'depende_de': ['clima'],
                          'descripcion': 'Calor acumulado desde la siembra'},
           'et0': {'tipo': 'indice',
                   'nombre': 'ET0',
                   'depende_de': ['clima'],
                   'descripcion': 'Evapotranspiración de referencia'},
           'lluvia': {'tipo': 'indice', 'nombre': 'lluvia acumulada', 'depende_de': ['clima']},
           'relieve': {'tipo': 'indice',
                       'nombre': 'índices del relieve',
                       'depende_de': ['elevacion'],
                       'descripcion': 'Índice de humedad, altura contra el lote y depresiones alrededor de cada '
                                      'estación'},
           'cobertura': {'tipo': 'modelo', 'nombre': 'cobertura calibrada', 'depende_de': ['ndvi']},
           'etapa_v6': {'tipo': 'modelo',
                        'nombre': 'fecha de V6',
                        'depende_de': ['grados_dia', 'bitacora'],
                        'descripcion': 'Grados-día desde la siembra. Sin cifra propia'},
           'etapa_vt': {'tipo': 'modelo',
                        'nombre': 'fecha de VT',
                        'depende_de': ['grados_dia', 'bitacora'],
                        'descripcion': 'Grados-día por hora desde la siembra'},
           'corte_visto': {'tipo': 'modelo',
                           'nombre': 'corte visto por satélite',
                           'depende_de': ['ndvi', 'retrodispersion'],
                           'descripcion': 'Entre la última escena verde y la primera cortada, afinado con el radar'},
           'etapa': {'tipo': 'modelo',
                     'nombre': 'etapa del maíz',
                     'depende_de': ['etapa_v6', 'etapa_vt', 'corte_visto']},
           'corte': {'tipo': 'modelo',
                     'nombre': 'fecha de corte',
                     'depende_de': ['grados_dia', 'bitacora'],
                     'descripcion': 'Grados-día por hora desde la siembra'},
           'balance': {'tipo': 'modelo',
                       'nombre': 'balance hídrico',
                       'depende_de': ['cobertura', 'et0', 'lluvia', 'bitacora', 'etapa_vt']},
           'balance_ks': {'tipo': 'modelo', 'nombre': 'estrés hídrico del balance', 'depende_de': ['balance']},
           'balance_etc': {'tipo': 'modelo',
                           'nombre': 'evapotranspiración del cultivo',
                           'depende_de': ['balance'],
                           'descripcion': 'ETc ajustada por estrés. Sin medición de ETc en campo'},
           'estres': {'tipo': 'modelo', 'nombre': 'ventanas de estrés', 'depende_de': ['balance_ks']},
           'riego_radar': {'tipo': 'modelo',
                           'nombre': 'riegos por radar',
                           'depende_de': ['retrodispersion'],
                           'descripcion': 'Riegos detectados con el radar'},
           'costo_agua': {'tipo': 'modelo', 'nombre': 'costo del agua', 'depende_de': ['bitacora']},
           'biomasa': {'tipo': 'modelo',
                       'nombre': 'biomasa estimada',
                       'depende_de': ['ndvi', 'clima', 'bitacora'],
                       'descripcion': 'Luz absorbida por el dosel de la siembra al corte. Sirve para ordenar lotes'},
           'pronostico_ndvi_7d': {'tipo': 'modelo',
                                  'nombre': 'pronóstico de NDVI a 7 días',
                                  'depende_de': ['ndvi', 'ndmi', 'retrodispersion', 'clima']},
           'pronostico_ndvi_21d': {'tipo': 'modelo',
                                   'nombre': 'pronóstico de NDVI a 21 días',
                                   'depende_de': ['ndvi', 'ndmi', 'retrodispersion', 'clima']},
           'pronostico_ndmi_7d': {'tipo': 'modelo',
                                  'nombre': 'pronóstico de NDMI a 7 días',
                                  'depende_de': ['ndmi', 'ndvi', 'retrodispersion', 'clima']},
           'alerta': {'tipo': 'modelo',
                      'nombre': 'alertas por lote',
                      'depende_de': ['ndvi'],
                      'descripcion': 'Corte o limpieza y arranque sobre el NDVI por escena'},
           'maiz': {'tipo': 'modelo',
                    'nombre': 'detección de maíz',
                    'depende_de': ['sentinel2'],
                    'descripcion': 'Probabilidad de maíz por lote con la serie de mayo a octubre'},
           'terreno': {'tipo': 'modelo',
                       'nombre': 'relieve del lote',
                       'depende_de': ['elevacion'],
                       'descripcion': 'Pendiente, desnivel y área que le drena a cada lote'},
           'terreno_escurre': {'tipo': 'modelo',
                               'nombre': 'escurrimiento',
                               'depende_de': ['elevacion'],
                               'descripcion': 'Hacia dónde escurre cada lote. Dentro de un lote no predice el '
                                              'encharcamiento'},
           'fgcc_canopeo': {'tipo': 'campo', 'nombre': 'cobertura en foto cenital', 'depende_de': ['fotos']},
           'revision_visual': {'tipo': 'campo',
                               'nombre': 'revisión visual de fotos',
                               'depende_de': ['fotos'],
                               'descripcion': 'Lectura de cada foto con visión por computadora'},
           'altura_cm': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'altura de planta'},
           'n_hojas_collar': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'hojas con collar'},
           'lcc_color_hoja': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'color de hoja'},
           'clorosis_n': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'clorosis'},
           'senescencia': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'senescencia'},
           'enrollamiento_foliar': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'enrollamiento de hoja'},
           'estres_hidrico': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'estrés hídrico anotado'},
           'condicion_suelo': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'condición del suelo'},
           'encharcamiento': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'encharcamiento'},
           'temperatura_planta': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'temperatura de planta'},
           'acame': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'acame'},
           'uniformidad': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'uniformidad'},
           'plagas': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'plagas'},
           'enfermedad_foliar': {'tipo': 'campo', 'depende_de': ['encuesta'], 'nombre': 'enfermedad foliar'}},
 'verificaciones': [{'campo': 'fgcc_canopeo',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'fgcc_canopeo',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'altura_cm',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'altura_cm',
                     'columna': 'vh_db',
                     'producto': 'retrodispersion',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'n_hojas_collar',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'lcc_color_hoja',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'lcc_color_hoja',
                     'columna': 'cire',
                     'producto': 'cire',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'clorosis_n',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'clorosis_n',
                     'columna': 'cire',
                     'producto': 'cire',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'senescencia',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'senescencia',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'enrollamiento_foliar',
                     'columna': 'dr_frac',
                     'producto': 'balance_ks',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'enrollamiento_foliar',
                     'columna': 'ndmi',
                     'producto': 'ndmi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'enrollamiento_foliar',
                     'columna': 'lst_menos_tmax',
                     'producto': 'lst',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'estres_hidrico',
                     'columna': 'dr_frac',
                     'producto': 'balance_ks',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'estres_hidrico',
                     'columna': 'ndmi',
                     'producto': 'ndmi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'condicion_suelo',
                     'columna': 'de_frac',
                     'producto': 'balance',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'condicion_suelo',
                     'columna': 'vv_db',
                     'producto': 'retrodispersion',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'condicion_suelo',
                     'columna': 'lluvia_7d',
                     'producto': 'lluvia',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'encharcamiento',
                     'columna': 'vv_db',
                     'producto': 'retrodispersion',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'encharcamiento',
                     'columna': 'lluvia_3d',
                     'producto': 'lluvia',
                     'confirma': True,
                     'valor': None,
                     'medida': None},
                    {'campo': 'encharcamiento',
                     'columna': 'twi_medio',
                     'producto': 'relieve',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'encharcamiento',
                     'columna': 'z_vs_lote_cm_30m',
                     'producto': 'relieve',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'encharcamiento',
                     'columna': 'depresion_max_cm_30m',
                     'producto': 'relieve',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'temperatura_planta',
                     'columna': 'lst_c',
                     'producto': 'lst',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'acame',
                     'columna': 'vh_cambio_db',
                     'producto': 'retrodispersion',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'uniformidad',
                     'columna': 'ndvi_desv',
                     'producto': 'ndvi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'plagas',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'plagas',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'enfermedad_foliar',
                     'columna': 'ndvi',
                     'producto': 'ndvi',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'enfermedad_foliar',
                     'columna': 'ndre',
                     'producto': 'ndre',
                     'confirma': False,
                     'valor': None,
                     'medida': None},
                    {'campo': 'fgcc_canopeo',
                     'columna': 'fc',
                     'producto': 'cobertura',
                     'confirma': True,
                     'valor': None,
                     'medida': None,
                     'derivada': True}]}

# Productos principales: lo que una pregunta puede pedir (sección 5 del diseño).
PRODUCTOS = ("cobertura", "balance", "balance_ks", "balance_etc", "estres", "etapa_vt", "etapa", "corte", "riego_radar",
             "costo_agua", "biomasa", "pronostico_ndvi_7d", "pronostico_ndmi_7d", "alerta", "maiz", "terreno_escurre")

# Otros nombres con los que se puede pedir un nodo, y los de las entradas del catálogo de modelos.
ALIAS = {
    "radar": "retrodispersion", "s1": "sentinel1", "s2": "sentinel2", "gdd": "grados_dia",
    "balance_hidrico": "balance", "ventanas_estres": "estres", "ventanas_de_estres": "estres",
    "etapas": "etapa", "riegos": "riego_radar", "riegos_radar": "riego_radar", "alertas": "alerta",
    "deteccion_maiz": "maiz", "escurrimiento": "terreno_escurre", "desempeno": "biomasa",
    "pronostico_ndvi": "pronostico_ndvi_7d", "pronostico_ndmi": "pronostico_ndmi_7d", "cobertura_calibrada": "cobertura",
}

# Nombres legibles de nodos que solo llegan por el catálogo.
NOMBRES = {
    "pronostico_ndvi_14d": "pronóstico de NDVI a 14 días", "pronostico_ndvi_30d": "pronóstico de NDVI a 30 días",
    "terreno_area_entra": "área que le drena al lote", "terreno_recibe_de": "lotes de los que recibe agua",
    "tarifas": "tarifas de referencia",
}


def leer_catalogo(ruta=None):
    """
    Lee granja/catalogo_modelos.json si existe y devuelve {modelo: ficha}. El archivo lo escribe
    granja/modelos_externos.py como {"granja": ..., "modelos": {modelo: ficha}}. Sin archivo devuelve {}.
    """
    ruta = ruta or RUTA_CATALOGO
    if not os.path.exists(ruta):
        return {}
    with open(ruta, encoding="utf8") as f:
        cat = json.load(f)
    if isinstance(cat, dict) and isinstance(cat.get("modelos"), (list, dict)):
        cat = cat["modelos"]
    if isinstance(cat, list):
        cat = {str(m.get("id") or m.get("modelo") or m.get("nombre")): m for m in cat if isinstance(m, dict)}
    return {k: v for k, v in cat.items() if isinstance(v, dict)}


def _cifra(m):
    """(número entre 0 y 1 o None, texto de la medida) de una ficha del catálogo."""
    num, texto = m.get("confiabilidad_num"), m.get("confiabilidad")
    if "confiabilidad_num" not in m and isinstance(texto, (int, float)) and not isinstance(texto, bool):
        num, texto = texto, m.get("medida")
    ok = isinstance(num, (int, float)) and not isinstance(num, bool) and 0.0 <= num <= 1.0
    return (float(num) if ok else None), (str(texto) if texto else None)


def con_catalogo(base, catalogo, dependencias=True):
    """
    Copia de un diccionario de grafo con el catálogo de modelos encima. De cada ficha se toman:
      confiabilidad_num   la confiabilidad del nodo (None si no es un número entre 0 y 1)
      confiabilidad       el texto de qué mide, que queda como medida
      ciega               si la cifra es ciega (None cuando no hay cifra)
      descripcion         la descripción
      entradas            dependencias, que se suman a las de la base. Una entrada que no sea nodo entra como fuente
    Un modelo del catálogo que no esté en la base entra como nodo nuevo de tipo modelo. Las cifras del catálogo mandan
    sobre las de la base. Con dependencias=False solo se toman las cifras.
    """
    d = {"nodos": {k: dict(v) for k, v in base["nodos"].items()}, "verificaciones": list(base.get("verificaciones", ()))}
    nodos = d["nodos"]
    canon = lambda k: ALIAS.get(str(k), str(k))                      # noqa: E731
    modelos = {canon(k): m for k, m in catalogo.items()}
    for nodo, m in modelos.items():
        a = nodos.setdefault(nodo, {"tipo": "modelo", "nombre": m.get("nombre") or NOMBRES.get(nodo, nodo.replace("_", " "))})
        if a["tipo"] != "modelo":
            continue                                                 # el catálogo solo habla de modelos
        if "confiabilidad_num" in m or "confiabilidad" in m:
            a["confiabilidad"], a["medida"] = _cifra(m)
            a["ciega"] = bool(m.get("ciega", False)) if a["confiabilidad"] is not None else None
        if m.get("descripcion"):
            a["descripcion"] = str(m["descripcion"])
    if dependencias:
        for nodo, m in modelos.items():
            a = nodos[nodo]
            entradas = m.get("entradas", m.get("depende_de"))
            if a["tipo"] != "modelo" or not isinstance(entradas, (list, tuple)):
                continue
            for e in map(canon, entradas):
                if e not in nodos:
                    nodos[e] = {"tipo": "fuente", "nombre": NOMBRES.get(e, e.replace("_", " "))}
            a["depende_de"] = _unicos(list(a.get("depende_de", ())) + [e for e in map(canon, entradas) if e != nodo])
    return d


_BASE = {}


def base(catalogo=None):
    """El grafo base del dominio. Usa granja/catalogo_modelos.json si existe (o el catálogo que se le pase)."""
    if catalogo is not None:
        return _con(catalogo)
    marca = os.path.getmtime(RUTA_CATALOGO) if os.path.exists(RUTA_CATALOGO) else None
    if _BASE.get("marca", 0) != marca:
        _BASE["grafo"], _BASE["marca"] = _con(leer_catalogo()), marca
    return _BASE["grafo"]


def _con(catalogo):
    """Si las dependencias que declara el catálogo cierran un ciclo, se quedan las aristas de la base y solo sus cifras."""
    try:
        return Grafo.desde_dict(con_catalogo(GRAFO_BASE, catalogo))
    except Ciclo:
        return Grafo.desde_dict(con_catalogo(GRAFO_BASE, catalogo, dependencias=False))


def explicar(producto, grafo=None):
    """Cadena, eslabón más débil y eslabones sin confirmar en campo de un producto. Ver Grafo.explicar."""
    g = grafo or base()
    return g.explicar(producto if producto in g.nodos else ALIAS.get(producto, producto))


def main():
    g = base()
    ar = g.aristas()
    por_tipo = {t: sum(1 for a in g.nodos.values() if a["tipo"] == t) for t in TIPOS}
    print("nodos: %d %s" % (len(g.nodos), por_tipo))
    print("aristas «depende de»: %d   «verificado por»: %d (confirmadas %d)" % (
        sum(1 for a in ar if a[2] == "depende_de"), sum(1 for a in ar if a[2] == "verificado_por"),
        sum(1 for n in g.nodos for v in g.verif[n] if v["confirma"])))
    print("catálogo de modelos:", "leído" if leer_catalogo() else "no está, va el grafo base sin cifras")
    for i, capa in enumerate(g.niveles()):
        print("nivel %d: %s" % (i, ", ".join(capa)))
    for p in [p for p in g.nodos if g.nodos[p]["tipo"] == "modelo"]:
        print("\n[%s] %s" % (p, g.explicar(p)["texto"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
