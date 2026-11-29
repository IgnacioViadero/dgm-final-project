# Sistema multiagente para el análisis de crédito al consumo

Un router y tres agentes especializados responden con una sola interfaz a las preguntas de
cálculo de un préstamo al consumo (cuota, coste total, TAE y ratio de endeudamiento) y a las
preguntas legales sobre la normativa que lo regula. El cerebro es un Qwen3-1,7B: el modelo
nunca hace las cuentas, siempre las hace una herramienta.

## Dónde está cada entregable

| Entregable | Dónde |
|---|---|
| Código y documentación | Este repositorio; la estructura, más abajo |
| Tests unitarios | [`tests/`](tests/) — ver [Tests](#tests) |
| Landing page y presentación | [`frontend/app.py`](frontend/app.py) — ver [Landing page](#landing-page-y-presentación) |
| Informe técnico (3 páginas) | [`docs/memoria/memoria_proyecto_final_dgm.pdf`](docs/memoria/memoria_proyecto_final_dgm.pdf) — ver [Memoria](#memoria-informe-técnico) |

## Estructura del proyecto

| Carpeta | Qué contiene |
|---|---|
| `agent_core/` | Piezas comunes: el LLM compartido, el bucle ReAct, la memoria y el parseo de salidas |
| `agents/` | Los especialistas; cada módulo expone `NAME`, `RULES` y `build(llm)` |
| `router/` | El orquestador: clasifica la pregunta y despacha al agente que toca |
| `tool_use/` | Las herramientas: matemática financiera pura, validada contra los datos de `data/` |
| `rag/` | Recuperación híbrida sobre el corpus normativo |
| `api/` | API FastAPI que expone el sistema |
| `frontend/` | La landing page en Streamlit, que es también el soporte de la presentación |
| `eval/`, `reports/` | Bancos de evaluación y los JSON de cada experimento (bitácora en `EXPERIMENTS.md`) |
| `docs/` | Documentación del proyecto y la memoria en LaTeX |
| `tests/` | Los tests unitarios |

## Requisitos

- Python 3.11
- [`uv`](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/IgnacioViadero/dgm-final-project.git
cd dgm-final-project
uv sync --extra llm --extra rag
```

Los extras declarados en `pyproject.toml` son `llm` (el modelo), `rag` (la recuperación) y
`viz` (las figuras del informe). Para pasar solo los tests basta con `uv sync`.

## Backend (API FastAPI)

```bash
uv run arca-api
```

La API queda en <http://localhost:8000>, con la documentación interactiva en
<http://localhost:8000/docs>. Para comprobar que funciona:

```bash
curl http://localhost:8000/health
```

## Landing page y presentación

La landing page es la aplicación Streamlit de [`frontend/app.py`](frontend/app.py). Con la API
ya arrancada, en otra terminal:

```bash
uv run streamlit run frontend/app.py
```

Queda en <http://localhost:8501>. Si la API está en otra máquina (por ejemplo, la DGX expuesta
con ngrok), cambia `API_URL` por esa dirección. En Windows (PowerShell):

```powershell
$env:API_URL="http://localhost:8000"; uv run streamlit run frontend/app.py
```

Las dos cosas a la vez, con Docker:

```bash
docker compose up chat-api chat-web
```

**La web es a la vez la landing page y el soporte de la presentación oral**: no hay un fichero
de diapositivas aparte. Está organizada en cinco pestañas que siguen el guion de la exposición,
y la última permite hacer la demostración en vivo delante del tribunal:

| Pestaña | Qué muestra |
|---|---|
| Fundamentos | El problema abordado, la matemática financiera y el punto de partida (ARCA) |
| Datos | Los bancos de preguntas, las métricas registradas y el corpus normativo |
| Arquitectura | El diagrama del sistema, el recorrido de una pregunta y las decisiones de diseño |
| Resultados | La mejora frente a ARCA, las configuraciones comparadas, las limitaciones y el trabajo futuro |
| Chatbot | La demostración: se pregunta al sistema en directo contra la API |

## Tests

Los tests están en [`tests/`](tests/), con la misma estructura que el código: `tests/agent_core/`,
`tests/agents/`, `tests/router/`, `tests/tool_use/` y `tests/eval/`, más los tests de la API y del
RAG en la raíz de la carpeta. Son 23 ficheros de test.

```bash
uv run pytest            # todo
make test                # lo mismo, por si prefieres el atajo
```

Para un subconjunto concreto:

```bash
uv run pytest tests/tool_use            # solo la matemática financiera
uv run pytest tests/agents/test_cuota_tae.py -v
uv run pytest -k tae                    # todo lo que toque la TAE
```

Ninguno necesita GPU ni red: el modelo se sustituye por el `FakeLLM` de
[`tests/conftest.py`](tests/conftest.py), que devuelve respuestas guionizadas, y las herramientas
que hacen HTTP van mockeadas. La configuración de pytest está en `pyproject.toml`, así que
`uv run pytest` sin argumentos ya recoge `tests/`.

## Memoria (informe técnico)

El informe de tres páginas está en [`docs/memoria/`](docs/memoria/):

- PDF listo para entregar: [`docs/memoria/memoria_proyecto_final_dgm.pdf`](docs/memoria/memoria_proyecto_final_dgm.pdf)
- Fuentes LaTeX: `main.tex` y una sección por fichero (`sec_problema`, `sec_sistema`,
  `sec_experimentos`, `sec_resultados`), más la figura de arquitectura en TikZ
- `figura_exactitud.py` regenera la figura de resultados leyendo los JSON de `reports/`

Para recompilarlo (con `pdflatex`, o con `tectonic`, que resuelve los paquetes solo):

```bash
cd docs/memoria
python figura_exactitud.py     # regenera la figura desde reports/
pdflatex main && pdflatex main
```

En `docs/memoria/README.md` está el detalle de dónde sale cada cifra del informe.

## Experimentos

Cada experimento deja su JSON en `reports/` y una entrada fechada en
[`EXPERIMENTS.md`](EXPERIMENTS.md): qué queríamos saber, qué pasó y qué concluimos.
