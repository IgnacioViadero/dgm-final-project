"""Tests del endpoint /chat con un orquestador falso (sin GPU, sin modelos)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.app import _split_sources, app, backends


class OrquestadorFalso:
    last_decision = SimpleNamespace(agent="rag")

    def run(self, pregunta, max_steps=6):
        self.pregunta = pregunta
        self.max_steps = max_steps
        return SimpleNamespace(
            final_answer="14\n\nFuentes: ley_16_2011.pdf, directiva.pdf",
            n_steps=3,
            tokens_used=2330,
            succeeded=True,
        )


class OrquestadorRoto(OrquestadorFalso):
    def run(self, pregunta, max_steps=6):
        raise RuntimeError("fallo")


@pytest.fixture(autouse=True)
def limpiar_backend():
    yield
    backends._cache.pop("agent", None)


def cliente(orquestador) -> TestClient:
    backends._cache["agent"] = orquestador
    return TestClient(app)


def mensaje(texto: str, role: str = "user") -> dict:
    return {"role": role, "content": texto}


def test_chat_devuelve_agente_y_fuentes():
    r = cliente(OrquestadorFalso()).post(
        "/chat", json={"messages": [mensaje("plazo de desistimiento")]}
    )
    assert r.status_code == 200
    datos = r.json()
    assert datos["answer"] == "14"
    assert datos["agent"] == "rag"
    assert datos["sources"] == ["ley_16_2011.pdf", "directiva.pdf"]
    assert datos["n_steps"] == 3
    assert datos["tokens_used"] == 2330
    assert datos["succeeded"] is True


def test_chat_usa_el_ultimo_mensaje_del_usuario():
    falso = OrquestadorFalso()
    mensajes = [
        mensaje("primera pregunta"),
        mensaje("respuesta anterior", "assistant"),
        mensaje("segunda pregunta"),
    ]
    r = cliente(falso).post("/chat", json={"messages": mensajes, "max_steps": 4})
    assert r.status_code == 200
    assert falso.pregunta == "segunda pregunta"
    assert falso.max_steps == 4


def test_chat_sin_mensajes_es_422():
    assert cliente(OrquestadorFalso()).post("/chat", json={"messages": []}).status_code == 422


def test_chat_sin_mensaje_de_usuario_es_422():
    r = cliente(OrquestadorFalso()).post(
        "/chat", json={"messages": [mensaje("hola", "assistant")]}
    )
    assert r.status_code == 422


def test_chat_rechaza_max_steps_fuera_de_rango():
    r = cliente(OrquestadorFalso()).post(
        "/chat", json={"messages": [mensaje("hola")], "max_steps": 0}
    )
    assert r.status_code == 422


def test_error_del_orquestador_es_500():
    r = cliente(OrquestadorRoto()).post("/chat", json={"messages": [mensaje("hola")]})
    assert r.status_code == 500
    assert r.json()["detail"]["phase"] == "agent"


def test_split_sources_con_y_sin_fuentes():
    assert _split_sources("174,09") == ("174,09", [])
    assert _split_sources("14\n\nFuentes: a.pdf, b.pdf") == ("14", ["a.pdf", "b.pdf"])