# -*- coding: utf-8 -*-
"""
ctxopt/turboquant.py  Caché KV comprimida con TurboQuant (Zandieh, Daliri, Hadian y Mirrokni, ICLR 2026,
arXiv:2504.19874), implementada aquí para MLX sin bibliotecas de terceros.

La DP decide cuántos tokens lee el modelo. TurboQuant decide cuántos bits ocupa en memoria cada token que sí entra.
Son complementarios: este módulo no cambia qué contexto se elige, solo cómo se guarda la caché KV de la respuesta.

Lo que hace, por cada vector de clave o de valor (una cabeza, un token):
  1. Guarda su norma en float16 y lo divide entre ella (queda en la esfera unitaria).
  2. Lo rota con una matriz ortogonal aleatoria fija. Tras la rotación, cada coordenada de un vector unitario sigue
     la densidad f(x) ∝ (1 − x²)^((d−3)/2) en [−1, 1] (casi una normal de varianza 1/d), sin importar el vector.
  3. Cuantiza cada coordenada con el cuantizador escalar óptimo en MSE para esa densidad (Lloyd-Max), con b bits.
  4. Empaqueta los códigos en palabras de 32 bits.
Para leer, desempaqueta, toma los centroides, deshace la rotación y multiplica por la norma.

Es la variante TurboQuant_mse del paper (la primera etapa). La segunda etapa (QJL de 1 bit sobre el residuo, para
productos internos sin sesgo) no está implementada. Tampoco el trato aparte de canales atípicos que usa el paper para
sus 2.5 y 3.5 bits: aquí los b bits son iguales en todos los canales.

En Qwen3-1.7B las claves no aguantan 4 bits: ni la cuantización afín de 4 bits de MLX ni TurboQuant de 4 bits
dejan el texto igual. Con claves de 8 bits y valores de 4 (6.1 bits por número, 2.6 veces menos memoria) el texto
sale igual (docs/turboquant.md). Por eso las claves y los valores llevan bits distintos, y el primer token, que hace de
sumidero de la atención, se guarda completo.

Uso:
    from ctxopt import turboquant
    turboquant.activar("k8v4")   # la caché KV de cada generación de mlx_lm: claves de 8 bits y valores de 4
    turboquant.activar(None)     # vuelve a la caché normal
    turboquant.memoria(turboquant.ULTIMA)   # bytes de la caché de la última generación, en uso y si fuera normal
"""
import math
from functools import lru_cache

import numpy as np

SEMILLA = 2026
BITS_VALIDOS = (2, 3, 4, 5, 6, 8)
COMPLETO = 16                     # bits de una clave sin comprimir (float16)
# MSE del paper para un vector unitario (Teorema 1): D_mse ≈ 0.36, 0.117, 0.03 y 0.009 para b = 1, 2, 3 y 4
D_MSE_PAPER = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}


# ----------------------------------------------------------------------
# cuantizador escalar óptimo (Lloyd-Max) para una coordenada de un vector unitario rotado
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def libro(d, bits, puntos=200001, iteraciones=300):
    """Centroides y fronteras del cuantizador de Lloyd-Max de b bits para la densidad de una coordenada de un
    vector uniforme en la esfera de dimensión d. Devuelve (centroides, fronteras, mse por coordenada)."""
    x = np.linspace(-1.0, 1.0, puntos)
    logf = (d - 3) / 2.0 * np.log(np.clip(1.0 - x * x, 1e-300, None))
    w = np.exp(logf - logf.max())
    w /= w.sum()
    k = 2 ** bits
    cdf = np.cumsum(w)
    c = np.interp((np.arange(k) + 0.5) / k, cdf, x)          # arranca en los cuantiles
    for _ in range(iteraciones):
        b = (c[1:] + c[:-1]) / 2
        celda = np.searchsorted(b, x)
        num = np.bincount(celda, weights=w * x, minlength=k)
        den = np.bincount(celda, weights=w, minlength=k)
        nuevo = np.where(den > 0, num / np.maximum(den, 1e-300), c)
        if np.max(np.abs(nuevo - c)) < 1e-12:
            c = nuevo
            break
        c = nuevo
    b = (c[1:] + c[:-1]) / 2
    celda = np.searchsorted(b, x)
    mse = float(np.sum(w * (x - c[celda]) ** 2))
    return c.astype(np.float32), b.astype(np.float32), mse


@lru_cache(maxsize=None)
def rotacion(d, semilla=SEMILLA):
    """Matriz ortogonal aleatoria d x d (QR de una gaussiana, con el signo de la diagonal corregido)."""
    g = np.random.default_rng(semilla).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    q *= np.sign(np.diag(r))
    return q.astype(np.float32)


def por_palabra(bits):
    """Cuántos códigos de b bits caben en una palabra de 32 bits."""
    return 32 // bits


def palabras(d, bits):
    return math.ceil(d / por_palabra(bits))


def bytes_por_vector(d, bits):
    """Bytes que ocupa un vector comprimido: sus palabras de códigos más la norma en float16."""
    return 4 * palabras(d, bits) + 2


# ----------------------------------------------------------------------
# cuantizar y reconstruir con MLX
# ----------------------------------------------------------------------
class Cuantizador:
    def __init__(self, d, bits):
        import mlx.core as mx
        if bits not in BITS_VALIDOS:
            raise ValueError("bits debe ser uno de %s" % (BITS_VALIDOS,))
        self.mx, self.d, self.bits = mx, d, bits
        c, b, self.mse_coord = libro(d, bits)
        self.centroides, self.fronteras = mx.array(c), mx.array(b)
        R = rotacion(d)
        self.R, self.Rt = mx.array(R), mx.array(R.T.copy())
        self.k = por_palabra(bits)
        self.W = palabras(d, bits)
        self.relleno = self.W * self.k - d
        self.corrimientos = mx.array((np.arange(self.k) * bits).astype(np.uint32))
        self.mascara = mx.array(np.uint32(2 ** bits - 1))

    def cuantiza(self, x, bloque=2048):
        """x (..., T, d) -> (códigos uint32 (..., T, W), normas float16 (..., T))."""
        mx = self.mx
        T = x.shape[-2]
        if T > bloque:                                   # por partes para no crear tensores gigantes
            partes = [self.cuantiza(x[..., i:i + bloque, :], bloque) for i in range(0, T, bloque)]
            return mx.concatenate([p[0] for p in partes], axis=-2), mx.concatenate([p[1] for p in partes], axis=-1)
        x = x.astype(mx.float32)
        n = mx.sqrt(mx.sum(x * x, axis=-1))
        u = x / mx.maximum(n, 1e-12)[..., None]
        y = u @ self.R
        # celda de Lloyd-Max por búsqueda binaria: b comparaciones por coordenada y nada de memoria extra
        cod = mx.zeros(y.shape, mx.uint32)
        for s_ in reversed(range(self.bits)):
            cand = cod + (1 << s_)
            cod = mx.where(y > mx.take(self.fronteras, cand - 1), cand, cod)
        if self.relleno:
            cod = mx.concatenate([cod, mx.zeros(cod.shape[:-1] + (self.relleno,), mx.uint32)], axis=-1)
        cod = cod.reshape(cod.shape[:-1] + (self.W, self.k))
        pal = mx.sum(mx.left_shift(cod, self.corrimientos), axis=-1).astype(mx.uint32)    # sin traslape: suma = OR
        return pal, n.astype(mx.float16)

    def reconstruye(self, pal, n, dtype=None):
        """(códigos, normas) -> x aproximado (..., T, d)."""
        mx = self.mx
        cod = mx.bitwise_and(mx.right_shift(pal[..., None], self.corrimientos), self.mascara)
        cod = cod.reshape(cod.shape[:-2] + (self.W * self.k,))[..., :self.d]
        y = mx.take(self.centroides, cod)
        x = (y @ self.Rt) * n.astype(mx.float32)[..., None]
        return x.astype(dtype) if dtype is not None else x


@lru_cache(maxsize=None)
def cuantizador(d, bits):
    return Cuantizador(d, bits)


# ----------------------------------------------------------------------
# caché KV de mlx_lm con TurboQuant
# ----------------------------------------------------------------------
def _clase_base():
    from mlx_lm.models.cache import KVCache
    return KVCache


def _define():
    """La clase hereda de la KVCache de mlx_lm para que la máscara y el recorte funcionen igual. No tiene atributo
    «bits» a propósito: mlx_lm usa su atención cuantizada afín si lo encuentra."""
    KVCache = _clase_base()

    class TurboQuantKVCache(KVCache):
        paso = 256

        def __init__(self, tq_bits=4, bits_k=8, sumidero=1):
            super().__init__()
            self.tq_bits, self.bits_k, self.sumidero = tq_bits, bits_k, sumidero
            self.kc = self.kn = self.vc = self.vn = None
            self.Q = self.Qk = None
            self.k0 = self.v0 = None                     # los primeros tokens (sumidero de la atención), completos

        def _crece(self, B, H, T):
            mx = self.Q.mx
            nuevos = ((T + self.paso - 1) // self.paso) * self.paso
            forma_v, forma_n = (B, H, nuevos, self.Q.W), (B, H, nuevos)
            forma_k = (B, H, nuevos, self.Qk.W) if self.Qk is not None else (B, H, nuevos, self.Q.d)
            tipo_k = mx.uint32 if self.Qk is not None else mx.float16
            ceros = lambda f, t: mx.zeros(f, t)  # noqa: E731
            if self.kc is None:
                self.kc, self.vc = ceros(forma_k, tipo_k), ceros(forma_v, mx.uint32)
                self.kn, self.vn = ceros(forma_n, mx.float16), ceros(forma_n, mx.float16)
            else:
                o = self.offset
                self.kc = mx.concatenate([self.kc[..., :o, :], ceros(forma_k, tipo_k)], axis=2)
                self.vc = mx.concatenate([self.vc[..., :o, :], ceros(forma_v, mx.uint32)], axis=2)
                self.kn = mx.concatenate([self.kn[..., :o], ceros(forma_n, mx.float16)], axis=2)
                self.vn = mx.concatenate([self.vn[..., :o], ceros(forma_n, mx.float16)], axis=2)

        def update_and_fetch(self, keys, values):
            B, H, T, D = keys.shape
            if self.Q is None:
                self.Q = cuantizador(D, self.tq_bits)
                self.Qk = cuantizador(D, self.bits_k) if self.bits_k != COMPLETO else None
            if self.Qk is not None:
                ck, nk = self.Qk.cuantiza(keys)
            else:
                ck, nk = keys.astype(self.Q.mx.float16), self.Q.mx.zeros(keys.shape[:-1], self.Q.mx.float16)
            cv, nv = self.Q.cuantiza(values)
            prev = self.offset
            if prev < self.sumidero:                      # guarda completos los primeros tokens
                m = min(self.sumidero - prev, T)
                k0, v0 = keys[..., :m, :], values[..., :m, :]
                self.k0 = k0 if self.k0 is None else self.Q.mx.concatenate([self.k0, k0], axis=2)
                self.v0 = v0 if self.v0 is None else self.Q.mx.concatenate([self.v0, v0], axis=2)
            if self.kc is None or prev + T > self.kc.shape[2]:
                self._crece(B, H, T)
            self.offset += T
            self.kc[..., prev:self.offset, :] = ck
            self.vc[..., prev:self.offset, :] = cv
            self.kn[..., prev:self.offset] = nk
            self.vn[..., prev:self.offset] = nv
            o = self.offset
            if self.Qk is not None:
                K = self.Qk.reconstruye(self.kc[..., :o, :], self.kn[..., :o], keys.dtype)
            else:
                K = self.kc[..., :o, :].astype(keys.dtype)
            V = self.Q.reconstruye(self.vc[..., :o, :], self.vn[..., :o], values.dtype)
            if self.k0 is not None:
                s = self.k0.shape[2]
                K = self.Q.mx.concatenate([self.k0.astype(keys.dtype), K[..., s:, :]], axis=2)
                V = self.Q.mx.concatenate([self.v0.astype(values.dtype), V[..., s:, :]], axis=2)
            return K, V

        @property
        def state(self):
            if self.kc is None:
                return []
            return [a for a in (self.kc, self.kn, self.vc, self.vn, self.k0, self.v0) if a is not None]

        @state.setter
        def state(self, v):
            self.kc, self.kn, self.vc, self.vn = v[:4]

        def empty(self):
            return self.kc is None

        @property
        def nbytes(self):
            """Bytes reservados en memoria (con el margen de 256 tokens que reserva también la caché normal)."""
            if self.kc is None:
                return 0
            return sum(a.nbytes for a in self.state)

        def bytes_en_uso(self):
            if self.kc is None:
                return 0
            B, H = self.kc.shape[:2]
            return B * H * self.offset * bytes_kv(self.Q.d, self.bits_k, self.tq_bits) + \
                B * H * min(self.offset, self.sumidero) * self.Q.d * 2 * 2

    return TurboQuantKVCache


_CLASE = {}


def TurboQuantKVCache(bits=4, bits_k=8, sumidero=1):  # noqa: N802  se usa como clase
    if "c" not in _CLASE:
        _CLASE["c"] = _define()
    return _CLASE["c"](bits, bits_k, sumidero)


def bytes_kv(d, bits_k, bits_v):
    """Bytes de la clave más el valor de un token en una cabeza."""
    k = d * 2 if bits_k == COMPLETO else bytes_por_vector(d, bits_k)
    return k + bytes_por_vector(d, bits_v)


# ----------------------------------------------------------------------
# interruptor: qué caché crea mlx_lm al generar
# ----------------------------------------------------------------------
ESTADO = {"modo": None, "original": None}
ULTIMA = []          # la caché de la última generación (para medir su memoria)

# Modos que se probaron en Qwen3-1.7B (docs/turboquant.md): las claves necesitan 8 bits; los valores aguantan 4.
MODOS = {
    "k8v4": {"bits_k": 8, "bits_v": 4, "nombre": "TurboQuant 6 bits (claves 8, valores 4)"},
    "k8v2": {"bits_k": 8, "bits_v": 2, "nombre": "TurboQuant 5 bits (claves 8, valores 2)"},
    "k4v4": {"bits_k": 4, "bits_v": 4, "nombre": "TurboQuant 4 bits en todo (como el paper)"},
}
SUMIDERO = 1         # el primer token (sumidero de la atención) se guarda completo


def modo(clave):
    """'' o None: caché normal. Una clave de MODOS, o 'k<b>v<b>' con cualquier par de bits válidos."""
    if not clave:
        return None
    if clave in MODOS:
        return MODOS[clave]
    import re
    m = re.fullmatch(r"k(\d+)v(\d+)", str(clave))
    if not m or int(m.group(2)) not in BITS_VALIDOS or int(m.group(1)) not in BITS_VALIDOS + (COMPLETO,):
        raise ValueError("modo de caché desconocido: %s" % clave)
    bk, bv = int(m.group(1)), int(m.group(2))
    return {"bits_k": bk, "bits_v": bv, "nombre": "TurboQuant claves %d, valores %d" % (bk, bv)}


def activar(clave):
    """clave: None o '' para la caché normal; un modo de MODOS ('k8v4', 'k8v2', 'k4v4') o 'k<b>v<b>'. Afecta las
    generaciones de mlx_lm (la respuesta del modelo); el analizador, con su propio prefijo, y el revisor, que no
    genera con caché, no cambian."""
    import importlib
    G = importlib.import_module("mlx_lm.generate")      # el módulo: mlx_lm.generate como atributo es la función
    m = modo(clave)
    if ESTADO["original"] is None:
        ESTADO["original"] = G.make_prompt_cache

        def hace(model, max_kv_size=None):
            mm = ESTADO["modo"]
            if mm is None:
                c = ESTADO["original"](model, max_kv_size=max_kv_size)
            else:
                c = [TurboQuantKVCache(mm["bits_v"], mm["bits_k"], SUMIDERO) for _ in range(len(model.layers))]
            ULTIMA[:] = c
            return c
        G.make_prompt_cache = hace
    ESTADO["modo"] = m


def memoria(caches):
    """Bytes de la caché KV en uso por los tokens que guarda, los que ocuparía la normal en float16 y los de cada
    modo de TurboQuant. Sirve para las dos clases de caché."""
    if not caches:
        return None
    c0 = caches[0]
    tq = hasattr(c0, "tq_bits")
    if tq:
        if c0.kc is None:
            return None
        B, H = c0.kc.shape[:2]
        D, tok = c0.Q.d, c0.offset
    else:
        if getattr(c0, "keys", None) is None:
            return None
        B, H, _, D = c0.keys.shape
        tok = c0.offset
    L = len(caches)
    por_tok = L * B * H                                 # parejas clave y valor por token
    normal = int(por_tok * tok * D * 2 * 2)
    modos = {k: int(por_tok * (tok * bytes_kv(D, v["bits_k"], v["bits_v"]) + min(tok, SUMIDERO) * D * 2 * 2))
             for k, v in MODOS.items()}
    out = {"tokens": int(tok), "capas": L, "cabezas_kv": int(H), "dim": int(D), "normal_bytes": normal, "modos": modos}
    if tq:
        out.update(modo="turboquant", bits_k=c0.bits_k, bits_v=c0.tq_bits,
                   en_uso_bytes=int(sum(c.bytes_en_uso() for c in caches)))
    else:
        out.update(modo="normal", bits_k=COMPLETO, bits_v=COMPLETO, en_uso_bytes=normal)
    out["bits_por_numero"] = round(8 * out["en_uso_bytes"] / max(1, por_tok * tok * D * 2), 2)
    return out
