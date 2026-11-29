# Sistema multiagente para el análisis de crédito al consumo

## Requisitos

- Python 3.11
- [`uv`](https://docs.astral.sh/uv/)

```bash
git clone [https://github.com/](https://github.com/)<usuario>/<repositorio>.git
cd <repositorio>
uv sync --extra rag --extra agent
```

## Backend (API FastAPI)

```bash
uv run arca-api
```

La API queda en <http://localhost:8000>, con la documentación interactiva en
<http://localhost:8000/docs>. Para comprobar que funciona:

```bash
curl http://localhost:8000/health
```

## Frontend (Streamlit)

En otra terminal, con la API ya arrancada:

```bash
uv run streamlit run frontend/app.py
```

La web queda en <http://localhost:8501>. Si la API está en otra máquina (por ejemplo, la DGX
expuesta con ngrok), cambia `API_URL` por esa dirección.

En Windows (PowerShell):

```powershell
$env:API_URL="http://localhost:8000"; uv run streamlit run frontend/app.py
```