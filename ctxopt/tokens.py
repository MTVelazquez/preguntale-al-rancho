# -*- coding: utf-8 -*-
"""
Conteo de tokens con el tokenizador del modelo que se evalua (Qwen3-4B-Instruct-2507).

El costo c(v) de cada nodo es el numero de tokens de su linea (incluido el salto
de linea). La suma de costos de las lineas coincide con el conteo del texto
concatenado salvo fusiones BPE en las fronteras; tests.py mide esa diferencia.
"""
import glob
import os

from tokenizers import Tokenizer

CANDIDATES = [
    os.environ.get("TOKENIZER_JSON", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "qwen3_tokenizer.json"),
    *glob.glob(os.path.expanduser("~/.lmstudio/models/*/Qwen3-4B-Instruct-2507*/tokenizer.json")),
]


class TokenCounter:
    def __init__(self, path=None):
        path = path or next((p for p in CANDIDATES if p and os.path.exists(p)), None)
        if path is None:
            # ultimo recurso: descarga el tokenizador de Hugging Face
            self.tok = Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
            self.path = "hf:Qwen/Qwen3-4B-Instruct-2507"
        else:
            self.tok = Tokenizer.from_file(path)
            self.path = os.path.abspath(path)

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def count_batch(self, texts, chunk=4096):
        out = []
        for i in range(0, len(texts), chunk):
            enc = self.tok.encode_batch(texts[i:i + chunk], add_special_tokens=False)
            out.extend(len(e.ids) for e in enc)
        return out
