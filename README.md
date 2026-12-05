# Pregúntale al rancho

Demo de un asistente que contesta en español preguntas sobre los datos de un rancho, con modelos de lenguaje chicos
que corren en una Mac, sin internet. Es la demo del proyecto del Equipo 4 de TC2038 Análisis y Diseño de Algoritmos
Avanzados, Tecnológico de Monterrey.

## Qué hace

Cada pregunta pasa por estas fases:

1. **Enrutador sin modelo.** Decide si la pregunta es del invernadero o del campo abierto.
2. **Lectura de la pregunta.** Reglas y Qwen3 (con un adaptador LoRA en el invernadero y Qwen3-4B en el campo) la
   convierten en un marco: qué dato, de dónde y de cuándo. Si no coinciden, decide un consenso.
3. **DP de mochila en árbol.** Los datos son un árbol (parte del rancho, lugar, variable, mes o semana, día). Una
   programación dinámica exacta elige qué nodos y en qué resolución lee el modelo, sin pasar de un presupuesto de
   tokens. Un nodo también puede mandar el resultado exacto de un cálculo (la opción de herramienta), que poda su
   subárbol.
4. **Qwen3-1.7B responde** con ese contexto, que suele medir de 100 a 300 tokens.
5. **Verificador.** Compara la respuesta con el cálculo exacto y la corrige si no coincide.
6. **Revisor Qwen3-4B.** Calla si el dato que se va a entregar no responde la pregunta.

Si a la pregunta le falta un dato, la demo pregunta de vuelta con opciones sacadas de los datos. Si la pregunta habla
de algo que el rancho no tiene, lo dice y cuenta qué datos sí tiene.

Dos ventanas:

- `/` muestra el proceso: la red de nodos y el camino de la pregunta, con lo que eligió la DP.
- `/vivo` muestra el tiempo de cada fase y la respuesta escribiéndose token por token. Ahí se puede cambiar la caché
  KV de la respuesta entre la normal y TurboQuant de 6, 5 o 4 bits (`ctxopt/turboquant.py`).

## Los datos

- **Invernadero.** Datos públicos del Autonomous Greenhouse Challenge 2019 de Wageningen University & Research
  (licencia CC0, doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7), en `data/agc2019/`. Son 6 compartimentos de
  tomate medidos cada 5 minutos del 16 de diciembre de 2019 al 29 de mayo de 2020.
- **Campo abierto.** Rancho Los Álamos es **un rancho ficticio**. Todos sus valores salen de
  `granja/rancho_ficticio.py`, un simulador con una semilla fija. No contiene datos de ningún rancho real.
  - 24 lotes de maíz forrajero, de A1 a F4, en 4 sectores (N1, N2, S1 y S2).
  - Del 1 de enero al 30 de noviembre de 2026. Siembra a mediados de mayo y corte a mediados de octubre.
  - Satélite óptico (NDVI, NDRE, NDMI, EVI, SAVI, CIre y MSI) cada 5 días, radar cada 6, clima diario y riegos de
    auxilio en los lotes del sur.
  - 12 estaciones de muestreo en los lotes centrales (C2, D2, C3 y D3), con visitas de campo cada 10 días: altura,
    hojas, cobertura, etapa, suelo, estrés, plagas y enfermedad.

## Requisitos

- Una Mac con Apple Silicon, porque los modelos corren con MLX.
- Python 3.12 y unos 6 GB de memoria libre para los tres modelos.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Los modelos se bajan una sola vez de Hugging Face: Qwen3-1.7B en 4 bits (unos 1 GB) y Qwen3-4B Instruct en 4 bits
(unos 2.3 GB).

```bash
.venv/bin/hf download mlx-community/Qwen3-1.7B-4bit
```

```bash
.venv/bin/hf download mlx-community/Qwen3-4B-Instruct-2507-4bit
```

Si ya tienes el de 4B en otra carpeta, pásala con la variable `QWEN4B`.

## Correr la demo

```bash
.venv/bin/python app/nuestro.py --port 8773
```

Abre http://localhost:8773 y http://localhost:8773/vivo. La primera vez arma la caché del árbol del invernadero en
`results/cache/`, y eso tarda unos minutos. Las siguientes veces carga en unos 30 segundos.

## Preguntas para probar

| Pregunta | Qué pasa |
|---|---|
| ¿Cuánto costó la calefacción en el compartimento Automatoes durante la semana del 2020-04-06 al 2020-04-12? | Invernadero: un valor con su cálculo exacto |
| ¿Qué compartimento tuvo el menor costo de calefacción durante el mes de enero de 2020? | Invernadero: un ranking entre los 6 compartimentos |
| ¿Cuál fue el NDVI promedio del lote C3 en julio de 2026? | Campo: un valor de un lote |
| ¿Cuánta lluvia cayó en el campo en agosto de 2026? | Campo: el clima del mes |
| ¿Qué lote tuvo el NDVI más alto el 11 de agosto de 2026? | Campo: un ranking entre los 24 lotes |
| ¿Cómo le fue a C3 en abril? | Le falta el dato: pregunta de vuelta con opciones |
| ¿Con qué fumigo la plaga de mi repollo? | Habla de algo que el rancho no tiene: lo dice |

## Pruebas

No necesitan los modelos ni internet. Tardan menos de un minuto.

```bash
.venv/bin/python tests/tests.py
```

```bash
.venv/bin/python tests/tests_rancho.py
```

```bash
.venv/bin/python tests/tests_turboquant.py
```

Qué revisan:

- **La DP es exacta.** Se compara con fuerza bruta en 1,100 árboles chicos y con OR-Tools CP-SAT, un solver de
  programación entera escrito aparte con las mismas reglas, en 60 árboles de 20 a 150 nodos y en las 60 preguntas del
  invernadero con 4 presupuestos. Da la misma utilidad y el mismo costo en todos. El greedy no llega al óptimo en 40
  de esos 60 árboles.
- **La selección es válida.** Respeta el presupuesto, una opción por nodo y la precedencia, y una opción de herramienta
  no deja entrar a su subárbol.
- **Las reducciones no cambian el óptimo.** Quitar subárboles sin utilidad y opciones dominadas da el mismo resultado.
- **El cálculo exacto coincide con las respuestas de referencia** de las preguntas del invernadero.
- **Los conjuntos retenidos no cambiaron.** Las preguntas de `data/semantic/holdout*` se comparan con su huella SHA-1.
- **El enrutador** manda cada pregunta canónica a su parte del rancho y pide aclaración cuando no se sabe.
- **TurboQuant** comprime la caché con el error que predice el artículo.

## Estructura

| Carpeta | Qué tiene |
|---|---|
| `ctxopt/` | La DP de mochila en árbol (`knapsack.py`), el árbol del invernadero, los analizadores, el consenso, el verificador y TurboQuant |
| `granja/` | El campo abierto: catálogo de variables, árbol, analizadores, herramientas y el rancho ficticio |
| `rancho/` | El enrutador, el revisor y la entrada única que junta las dos partes |
| `app/` | La demo: servidor (`nuestro.py`), las dos páginas y el filtro de palabras que el rancho no conoce (`ajenas.py`) |
| `tests/` | Las pruebas |
| `experiments/` | Los scripts de experimentos que usan las pruebas |
| `results/parser_lora/` | El adaptador LoRA del analizador del invernadero |
| `data/agc2019/` | Los datos públicos del invernadero |
| `data/semantic/` | Las preguntas del invernadero: de diseño, de contraste y los conjuntos retenidos |

## Licencia

El código es MIT (`LICENSE`). Autores: Marcelo Treviño Velázquez, Aarón Vicente Oliva Alemán, Andrés Antonio
Palacios Treviño y Daniel Iván González Morejón.

## Licencias de terceros

- Datos del Autonomous Greenhouse Challenge 2019: CC0.
- Modelos Qwen3 de Alibaba: Apache 2.0. El adaptador LoRA se entrenó sobre Qwen3-1.7B.
- Fuentes Manrope y Source Sans 3: SIL Open Font License.
- El logotipo es del Tecnológico de Monterrey.
