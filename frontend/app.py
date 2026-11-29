"""Web del proyecto en Streamlit: fundamentos, arquitectura, resultados, datos y chatbot.

    uv run streamlit run frontend/app.py
"""
import os

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://localhost:8000")
EJEMPLOS = [
    # Cuota mensual
    "¿Cuál es la cuota mensual de un préstamo de 10111.33 euros a 36 meses con un tipo nominal anual del 8.96% y una comisión de apertura de 135.83 euros?",  # 321.35
    "¿Cuál es la cuota mensual de un préstamo de 14832.41 euros a 36 meses con un tipo nominal anual del 7.99% y una comisión de apertura de 115.69 euros?",  # 464.73
    "¿Cuál es la cuota mensual de un préstamo de 12831.73 euros a 24 meses con un tipo nominal anual del 14.92% y una comisión de apertura de 234.29 euros?",  # 621.68
    "¿Cuál es la cuota mensual de un préstamo de 22804.07 euros a 12 meses con un tipo nominal anual del 5.09% y una comisión de apertura de 283.30 euros?",  # 1953.14

    # Coste total
    "¿Cuál es el coste total de un préstamo de 5247.81 euros a 12 meses con un tipo nominal anual del 7.88%, una comisión de apertura de 74.95 euros y una cuota mensual de 456.21 euros?",  # 301.66
    "¿Cuál es el coste total de un préstamo de 6689.56 euros a 24 meses con un tipo nominal anual del 8.80%, una comisión de apertura de 111.50 euros y una cuota mensual de 305.00 euros?",  # 741.94
    "¿Cuál es el coste total de un préstamo de 5470.15 euros a 48 meses con un tipo nominal anual del 12.89%, una comisión de apertura de 8.09 euros y una cuota mensual de 146.45 euros?",  # 1567.54
    "¿Cuál es el coste total de un préstamo de 6023.81 euros a 24 meses con un tipo nominal anual del 9.90%, una comisión de apertura de 16.90 euros y una cuota mensual de 277.69 euros?",  # 657.65

    # TAE
    "¿Cuál es la TAE de un préstamo de 8329.41 euros a 24 meses con un tipo nominal anual del 7.05%, una comisión de apertura de 114.24 euros y una cuota mensual de 373.12 euros?",  # 8.75
    "¿Cuál es la TAE de un préstamo de 10326.53 euros a 36 meses con un tipo nominal anual del 6.80%, una comisión de apertura de 65.86 euros y una cuota mensual de 317.91 euros?",  # 7.48
    "¿Cuál es la TAE de un préstamo de 11057.49 euros a 36 meses con un tipo nominal anual del 6.68%, una comisión de apertura de 195.79 euros y una cuota mensual de 339.81 euros?",  # 8.18
    "¿Cuál es la TAE de un préstamo de 17956.53 euros a 24 meses con un tipo nominal anual del 6.06%, una comisión de apertura de 161.45 euros y una cuota mensual de 796.33 euros?",  # 7.18

    # Ratio de endeudamiento
    "Con unos ingresos netos de 2127.00 euros al mes, otras deudas mensuales de 4.05 euros y una cuota de 288.08 euros para el nuevo préstamo, ¿cuál es mi ratio de endeudamiento?",  # 13.73
    "Con unos ingresos netos de 1868.90 euros al mes, otras deudas mensuales de 156.26 euros y una cuota de 269.43 euros para el nuevo préstamo, ¿cuál es mi ratio de endeudamiento?",  # 22.78
    "Con unos ingresos netos de 2254.55 euros al mes, otras deudas mensuales de 200.01 euros y una cuota de 737.99 euros para el nuevo préstamo, ¿cuál es mi ratio de endeudamiento?",  # 41.60
    "Con unos ingresos netos de 2059.28 euros al mes, otras deudas mensuales de 193.08 euros y una cuota de 2332.81 euros para el nuevo préstamo, ¿cuál es mi ratio de endeudamiento?",  # 122.66

    # RAG (normativa)
    "¿Cuál es el derecho del prestamista en caso de reembolso anticipado del crédito?",
    "¿Qué ocurre si los datos obligatorios figuran en el contrato de crédito pero son inexactos?",  # Ley 16/2011 · las consecuencias se modulan según el perjuicio al consumidor
    "¿Qué obligación de confidencialidad tienen los profesionales que trabajan para las autoridades competentes en crédito al consumo?",  # Directiva · secreto profesional
    "¿Qué debe indicar el contrato de crédito sobre el reembolso anticipado del préstamo?",  # Directiva · descripción de las condiciones del reembolso anticipado
]

GRAF_ESTILO = '''
    bgcolor="transparent"; rankdir=LR; nodesep=0.35; ranksep=0.55;
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12,
          color="#38bdf8", fillcolor="#0f172a", fontcolor="white", penwidth=1.3];
    edge [color="#94a3b8", fontcolor="#94a3b8", fontname="Helvetica", fontsize=10];
'''

FLUJO = f'''
digraph G {{
    {GRAF_ESTILO}
    P  [label="Pregunta"];
    R  [label="Router\\n(LLM)", fillcolor="#082f49"];
    A1 [label="Cuota · TAE", color="#34d399"];
    A2 [label="Coste · Ratio", color="#34d399"];
    A3 [label="RAG legal", color="#34d399"];
    T1 [label="4 herramientas\\ncredit_math", color="#94a3b8"];
    T2 [label="2 herramientas\\ncredit_math", color="#94a3b8"];
    T3 [label="Búsqueda híbrida\\nLey · Directiva", color="#94a3b8"];
    S  [label="Respuesta", fillcolor="#082f49"];
    P -> R;
    R -> A1; R -> A2; R -> A3;
    A1 -> T1; A2 -> T2; A3 -> T3;
    T1 -> S; T2 -> S; T3 -> S;
    D  [label="Si el router no se entiende:\\nagente por defecto", shape=note, color="#f59e0b", fontcolor="#f59e0b"];
    R -> D [style=dashed, color="#f59e0b"];
}}
'''

CEREBRO = f'''
digraph G {{
    {GRAF_ESTILO}
    rankdir=BT;
    C  [label="Cerebro: Qwen3-1,7B\\n(una sola instancia en GPU)", fillcolor="#082f49", fontsize=13];
    R  [label="Router"];
    A1 [label="Agente\\nCuota · TAE", color="#34d399"];
    A2 [label="Agente\\nCoste · Ratio", color="#34d399"];
    A3 [label="Agente\\nRAG", color="#34d399"];
    C -> R  [style=dashed]; C -> A1 [style=dashed]; C -> A2 [style=dashed]; C -> A3 [style=dashed];
}}
'''

RAG = f'''
digraph G {{
    {GRAF_ESTILO}
    Q  [label="Pregunta"];
    L  [label="Búsqueda léxica\\n(BM25)\\npalabras exactas", color="#f59e0b"];
    E  [label="Búsqueda semántica\\n(embeddings)\\nsignificado", color="#a78bfa"];
    N  [label="Normalizar\\npuntuaciones"];
    F  [label="Fusión\\nλ = 0,6", fillcolor="#082f49", fontsize=14];
    K  [label="Mejores\\npasajes"];
    G  [label="Agente RAG\\n(LLM)", color="#34d399"];
    S  [label="Respuesta\\n+ fuentes", fillcolor="#082f49"];
    Q -> L; Q -> E; L -> N; E -> N; N -> F; F -> K; K -> G; G -> S;
    D  [label="Ley 16/2011\\nDirectiva (UE) 2023/2225", shape=folder, color="#94a3b8"];
    D -> L [style=dashed]; D -> E [style=dashed];
}}
'''

SVG = """
<style>body{margin:0;background:#1e293b;border-radius:12px}</style>
<svg viewBox="0 0 900 340" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">
<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#94a3b8"/></marker></defs>
<g font-family="system-ui" font-size="15" fill="#e2e8f0" text-anchor="middle">
<rect x="20" y="140" width="130" height="60" rx="10" fill="#0b1220" stroke="#38bdf8"/><text x="85" y="176">Pregunta</text>
<rect x="210" y="140" width="150" height="60" rx="10" fill="#0b1220" stroke="#38bdf8"/><text x="285" y="167">Orquestador</text><text x="285" y="187" font-size="12" fill="#94a3b8">+ router (LLM)</text>
<rect x="470" y="20" width="190" height="80" rx="10" fill="#0b1220" stroke="#4ade80"/><text x="565" y="52">Agente cuota_tae</text><text x="565" y="74" font-size="12" fill="#94a3b8">cuota · TAE</text>
<rect x="470" y="130" width="190" height="80" rx="10" fill="#0b1220" stroke="#4ade80"/><text x="565" y="162">Agente coste_ratio</text><text x="565" y="184" font-size="12" fill="#94a3b8">coste total · endeudamiento</text>
<rect x="470" y="240" width="190" height="80" rx="10" fill="#0b1220" stroke="#4ade80"/><text x="565" y="272">Agente rag</text><text x="565" y="294" font-size="12" fill="#94a3b8">normativa + fuentes</text>
<rect x="730" y="50" width="150" height="60" rx="10" fill="#1e293b" stroke="#94a3b8"/><text x="805" y="86">Herramientas</text>
<rect x="730" y="250" width="150" height="60" rx="10" fill="#1e293b" stroke="#94a3b8"/><text x="805" y="276">Corpus legal</text><text x="805" y="296" font-size="12" fill="#94a3b8">búsqueda híbrida</text>
</g>
<g stroke="#94a3b8" stroke-width="2" fill="none" marker-end="url(#a)">
<path d="M150 170 H210"/><path d="M360 160 L470 70"/><path d="M360 170 H470"/><path d="M360 180 L470 280"/>
<path d="M660 60 L730 70"/><path d="M660 170 L735 100"/><path d="M660 280 H730"/>
</g></svg>
"""

st.set_page_config(page_title="Sistema multiagente de crédito al consumo", page_icon="💶", layout="centered")
st.title("Sistema multiagente para el análisis de crédito al consumo")
st.caption(
    "Un router y tres agentes especializados responden con una sola interfaz a preguntas de cálculo "
    "(cuota, coste total, TAE, ratio de endeudamiento) y a preguntas legales, con un Qwen3-1,7B. "
)


def tabla(columnas: list[str], filas: list[list[str]]) -> None:
    """Tabla Markdown: las celdas largas se ajustan en varias líneas en vez de recortarse."""
    def celda(texto) -> str:
        return str(texto).replace("|", "\\|").replace("\n", " ")

    cabecera = "| " + " | ".join(celda(c) for c in columnas) + " |"
    separador = "|" + "|".join([":--"] * len(columnas)) + "|"
    cuerpo = "\n".join("| " + " | ".join(celda(c) for c in fila) + " |" for fila in filas)
    st.markdown(f"{cabecera}\n{separador}\n{cuerpo}")


t_fund, t_arq, t_datos, t_res, t_chat = st.tabs(
    ["Fundamentos", "Arquitectura", "Datos", "Resultados", "Chatbot"]
)

# ------------------------------------------------------------------ fundamentos
with t_fund:
    st.header("Definición del problema")
    st.write(
        "El sistema contesta dos clases de preguntas sobre un préstamo al consumo. Las primeras piden un "
        "número y son de cuatro tipos: cuota mensual, coste total, TAE y ratio de endeudamiento. Las "
        "segundas son conceptuales o legales. La restricción que define el problema es el tamaño del "
        "modelo: el cerebro es un Qwen3-1,7B en una GPU propia, así que la solución no puede apoyarse en "
        "su capacidad aritmética."
    )

    st.subheader("Matemática financiera")
    ANCHOS = [2, 4, 5]

    def cabecera():
        a, b, c = st.columns(ANCHOS)
        a.markdown("**Concepto**")
        b.markdown("<div style='text-align:center;font-weight:700'>Fórmula</div>", unsafe_allow_html=True)
        c.markdown("**Qué significa**")
        st.markdown("<hr style='margin:4px 0 6px;border:0;border-top:2px solid #38bdf8'>", unsafe_allow_html=True)

    def fila(concepto, formula, texto, es_latex=True):
        a, b, c = st.columns(ANCHOS, vertical_alignment="center")
        a.markdown(f"**{concepto}**")
        if es_latex:
            b.latex(formula)
        else:
            b.markdown(f"<div style='text-align:center'>{formula}</div>", unsafe_allow_html=True)
        c.markdown(texto)
        st.markdown("<hr style='margin:6px 0;border:0;border-top:1px solid #334155'>", unsafe_allow_html=True)

    cabecera()
    fila("Cuota (sistema francés)", r"c=\frac{P\,i}{1-(1+i)^{-n}}",
         "c es la cuota mensual, P el principal, i el tipo mensual (nominal anual / 12) y n el número de cuotas. "
         "Obliga a elevar un número a una potencia igual al número de meses.")
    fila("Coste total", r"C=c\,n-P", "Intereses (más la comisión de apertura, si la hay) sobre lo prestado.")
    fila("TAE", "Sin fórmula cerrada",
         "Tipo anual equivalente que iguala el valor actual de las cuotas con lo recibido, incluidas "
         "comisiones. Se obtiene por aproximaciones sucesivas.", es_latex=False)
    fila("Ratio de endeudamiento", r"R=\frac{D+c}{I}\cdot 100",
         "R en porcentaje, D las deudas mensuales previas, c la nueva cuota e I los ingresos mensuales.")

    st.subheader("Punto de partida: ARCA")
    st.write(
        "ARCA es el proyecto anterior del equipo sobre estos mismos problemas. Su fase 1 partió de un "
        "Qwen3-0,6B que respondía sin herramientas, y la mejor de sus tres versiones (base, SFT y GRPO) "
        "resolvió 23 de los 90 problemas de test, con 0 de 23 en cuota y 0 de 21 en TAE. En la fase 4, un "
        "agente con una herramienta (`loan_metrics`) llegó a 13 de 23 tareas con un Qwen3-1,7B, una cifra "
        "optimista porque las correcciones se hicieron mirando ese mismo banco."
    )
    tabla(
        ["Fallo de ARCA", "Qué ocurría", "Cómo se evita ahora"],
        [
            ["Comisión de apertura omitida",
             "La herramienta tenía argumentos opcionales: si faltaba la comisión, asumía cero y devolvía una TAE incorrecta que parecía válida (por ejemplo 10,36 % en lugar de 12,60 %).",
             "Los argumentos son obligatorios: si falta uno, la herramienta devuelve un error que dice qué dato falta."],
            ["Suma hecha por el modelo",
             "Con un tipo dado como Euríbor más un diferencial, el modelo sumaba él mismo dentro del texto y se equivocaba.",
             "La herramienta `get_variable_rate` suma el diferencial."],
            ["Respuesta sin herramienta",
             "El modelo contestaba con una cifra sin haber llamado a ninguna herramienta.",
             "Herramientas más simples, con un único número de salida."],
        ],
    )

    st.subheader("Técnicas empleadas")
    tabla(
        ["Técnica", "En qué consiste", "Para qué se usa aquí"],
        [
            ["Router", "Se llama una vez al modelo con la lista de agentes y se le pide el nombre del elegido en JSON.", "Repartir cada pregunta al especialista adecuado; si la respuesta no se interpreta, se usa un agente por defecto."],
            ["ReAct", "Bucle que alterna razonamiento y llamadas a herramientas hasta dar una respuesta final.", "Los tres especialistas son instancias del mismo bucle."],
            ["Herramientas con argumentos obligatorios", "Si falta un dato la herramienta no calcula y devuelve un error que dice qué falta.", "Evitar que un valor por defecto produzca una TAE incorrecta con apariencia válida."],
            ["RAG", "Búsqueda de pasajes en documentos normativos y respuesta a partir de ellos, con fuentes.", "Responder las preguntas conceptuales y legales."],
        ],
    )

# ----------------------------------------------------------------- arquitectura
with t_arq:
    st.header("Diseño del sistema y decisiones de arquitectura")
    st.write(
        "El sistema se organiza en tres capas: el router, los especialistas y las herramientas. Los tres "
        "especialistas comparten una única instancia del modelo, así que añadir un agente no consume más GPU."
    )
    components.html(SVG, height=400)
    tabla(
        ["Capa", "Componente", "Función"],
        [
            ["1", "Router", "Clasificador que recibe la pregunta y decide qué agente debe atenderla."],
            ["2", "Cuota y TAE", "Cuatro herramientas: calculate_monthly_payment, calculate_apr, get_euribor y get_variable_rate."],
            ["2", "Coste y ratio", "Dos herramientas: calculate_total_cost y calculate_debt_ratio. Devuelven un único número con dos decimales."],
            ["2", "RAG", "Busca los pasajes relevantes en los documentos normativos y responde citando sus fuentes."],
            ["3", "credit_math", "Módulo de Python puro con las fórmulas financieras."],
        ],
    )

    
    st.subheader("Qué pasa con una pregunta")
    st.graphviz_chart(FLUJO, use_container_width=True)

    st.subheader("El RAG híbrido")
    st.graphviz_chart(RAG, use_container_width=True)
    st.latex(r"\text{score} = \lambda \cdot s_{\text{semántico}} + (1-\lambda)\cdot s_{\text{léxico}}, \quad \lambda = 0{,}6")
    st.subheader("ARCA frente al proyecto final")
    tabla(
        ["", "ARCA", "Proyecto final"],
        [
            ["Estructura", "Un agente con una herramienta (`loan_metrics`)", "Router y tres especialistas"],
            ["Herramienta de cálculo", "Una de siete argumentos que devuelve las cuatro métricas a la vez", "Una herramienta por métrica, que devuelve un único número"],
            ["Cerebro", "Qwen3-1,7B con razonamiento explícito", "Qwen3-1,7B compartido, razonamiento explícito apagado"],
        ],
    )
    st.subheader("Decisiones de diseño")
    tabla(
        ["Decisión", "Motivo"],
        [
            ["Argumentos obligatorios", "Si el modelo no pasaba la comisión de apertura, ARCA suponía que valía cero sin avisar. Ahora la herramienta devuelve un error que indica qué dato falta y el modelo la vuelve a llamar."],
            ["Pasos intermedios dentro de la herramienta", "Las herramientas resuelven los pasos intermedios en lugar de encadenarlos el modelo, que es donde fallaba ARCA."],
            ["Dos especialistas de cálculo, no cuatro", "Cuota y TAE comparten datos y herramientas, y cada agente añadido introduce una clase más en la decisión del router. Es una decisión de ingeniería y no una medición."],
            ["Cerebro intercambiable", "Una variable de entorno elige entre el modelo local y el servicio central, lo que permite medir el efecto del tamaño."],
        ],
    )

# -------------------------------------------------------------------- resultados
with t_res:
    st.header("Evaluación y análisis de resultados")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test (90): C3 frente a ARCA", "89 / 90", "frente a 23 / 90")
    k2.metric("Banco completo (600)", "598 / 600", "99,7 %")
    k3.metric("Cuota y TAE", "150 / 150", "cada tipo (ARCA: 0)")
    k4.metric("Errores del router", "0 / 600")

    st.subheader("La mejora frente a ARCA")
    st.write(
        "El mejor modelo de la fase 1 de ARCA, un Qwen3-0,6B sin herramientas, resolvía 23 de los 90 "
        "problemas de test. El sistema con router resuelve 89 de esos 90. Lo decisivo es dónde estaba "
        "el agujero: cuota y TAE, que los tres modelos de la fase 1 fallaban siempre, el sistema multiagente las resuelve todas. "
    )
    st.markdown("**Problemas correctos sobre los 90 de test**")
    st.bar_chart(
        pd.DataFrame(
            {"correctos": [4, 13, 23, 89, 90]},
            index=["ARCA base", "ARCA SFT", "ARCA GRPO", "Sist. Multiagente (1,7B)", "Sist. Multiagente (27B)"],
        )
    )

    st.subheader("Configuraciones comparadas")
    tabla(
        ["Configuración", "Qué es", "Banco de 600", "Test (90)"],
        [
            ["monolítico", "Un agente con `loan_metrics` (arquitectura de ARCA sobre el bucle nuevo)", "597/600 · 99,5 % [98,5; 99,8]", "89–90"],
            ["Con router", "Sistema completo; la única que mide también el reparto", "598/600 · 99,7 %", "89/90"],
            ["27B", "Sistema multiagente con el cerebro grande (Qwen3.8-27B-FP8)", "—", "90/90"],
        ],
    )

    st.subheader("Qué aporta frente a un solo agente")
    st.write(
        "El sistema multiagente mejora al agente único en alcance y en robustez, sin perder exactitud: "
        "el monolítico acierta 597 de 600 y el sistema con router 598 de 600, una diferencia compatible "
        "con el azar. La mejora grande frente a ARCA viene del rediseño de las herramientas."
    )
    tabla(
        ["Aspecto", "Agente único (C1)", "Sistema multiagente", "Qué significa"],
        [
            ["Alcance", "Solo cálculo", "Cálculo y normativa en una sola interfaz",
             "El agente legal entra como un especialista más, sin tocar los demás."],
            ["Fallos de ratio", "2", "0",
             "Los 2 fallos del monolítico vienen de que su `monthly_income` es opcional; en los especialistas, cada herramienta lo exige."],
            ["Reparto de preguntas", "No aplica", "600 de 600",
             "El router envía cada pregunta numérica al especialista que toca."],
            ["Coste", "3.736 tokens por pregunta", "4.155 tokens por pregunta",
             "Un 11 % más de tokens por pregunta."],
        ],
    )

    st.subheader("El modelo pequeño basta")
    tabla(
        ["", "Qwen3-1,7B (GPU propia)", "Qwen3.8-27B-FP8 (servicio compartido)"],
        [
            ["Aciertos sobre 90 de test", "89–90 según la corrida (C1 y C2)", "90/90 en las dos arquitecturas, con y sin razonamiento"],
            ["Latencia por pregunta", "7,9 a 11,0 s", "2,0 a 5,1 s"],
            ["Tokens por pregunta", "4.155", "6.519"],
            ["Recursos", "3,45 GB en la GPU propia", "Depende de un servicio compartido"],
        ],
    )

    st.subheader("Limitaciones")
    st.markdown(
        "- El orquestador envía cada pregunta a un único especialista, sin descomponer las compuestas: una que pida "
        "la cuota y la ley a la vez se contesta solo en parte.\n"
        "- El verificador anterior está diseñado, pero no implementado.\n"
    )

    st.subheader("Trabajo Futuro")
    st.markdown(
        "- Descomposición de preguntas compuestas. Que el orquestador divida una pregunta en "
        "subpreguntas, las envíe a varios especialistas y combine las respuestas.\n"
        "- Más productos y preguntas reales. Otros sistemas de amortización, carencia y "
        "amortización anticipada, y una evaluación con preguntas redactadas por usuarios.\n"
        "- Preguntas más difíciles e implícitas. Reformular el banco con enunciados más complejos y sin "
        "nombrar la métrica: por ejemplo, «¿cuánto pagaría al mes?» o «¿cuánto me cuesta realmente este "
        "préstamo?», en lugar de «calcula la cuota» o «calcula la TAE». Esto mediría el reparto del router y "
        "la elección de herramienta cuando la pregunta no delata el tipo, y el banco actual, con enunciados "
        "explícitos, no lo cubre.\n"
    )

# ------------------------------------------------------------------------ datos
with t_datos:
    st.header("Datos")
    st.write(
        "El banco numérico contiene preguntas de los cuatro tipos del dominio: cuota mensual, coste total del "
        "crédito, TAE y ratio de endeudamiento. Una respuesta es correcta cuando el número final coincide con el "
        "esperado con tolerancia de 0,01."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Problemas", "600")
    c2.metric("Por tipo", "150")
    c3.metric("Test", "90")
    c4.metric("Entrenamiento", "510")

    st.subheader("Métricas registradas por pregunta")
    tabla(
        ["Métrica", "Para qué sirve"],
        [
            ["Acierto", "Número final igual al esperado con tolerancia 0,01."],
            ["Pasos y tokens", "Coste de resolver cada pregunta."],
            ["Latencia", "Tiempo de respuesta."],
            ["¿Emitió una llamada a herramienta?", "La tasa de «no emite tool call» interesa especialmente por ser el fallo dominante de ARCA."],
            ["¿Repitió una llamada ya hecha?", "Detecta bucles."],
            ["Acierto del reparto", "Si el router eligió el agente correcto."],
        ],
    )
    st.subheader("Corpus normativo")
    st.markdown(
            """
    | Documento | Fichero | Idioma | Estado |
    |:--|:--|:--|:--|
    | [Ley 16/2011, de contratos de crédito al consumo (texto consolidado)](https://www.boe.es/buscar/pdf/2011/BOE-A-2011-10970-consolidado.pdf) | `ley_16_2011_credito_consumo.pdf` | es | Incluido |
    | [Directiva (UE) 2023/2225 relativa a los contratos de crédito al consumo](https://www.boe.es/doue/2023/2225/L00001-00067.pdf) | `directiva_ue_2023_2225_credito_consumo.pdf` | es | Incluida |
    """
    )

# ---------------------------------------------------------------------- chatbot
if "historial" not in st.session_state:
    st.session_state.historial = []


def pintar(turno: dict) -> None:
    with st.chat_message(turno["role"]):
        st.markdown(turno["content"])
        meta = turno.get("meta")
        if meta:
            st.caption(f"Agente: {meta['agente']} · {meta['pasos']} pasos · {meta['tokens']} tokens")
            if meta["fuentes"]:
                st.caption("Fuentes: " + ", ".join(meta["fuentes"]))


with t_chat:
    st.header("Chatbot")
    st.write(
        "Pregunta al sistema multiagente. Cada pregunta se responde de forma independiente y se envía a un único "
        "especialista: una pregunta que mezcle cálculo y normativa se contesta solo en parte. Puede tardar desde "
        "unos segundos hasta un par de minutos."
    )
    elegido = None
    col_sel, col_env = st.columns([5, 1], vertical_alignment="bottom")
    with col_sel:
        ejemplo = st.selectbox(
            "Preguntas de ejemplo",
            EJEMPLOS,
            index=None,
            placeholder="Elige una pregunta de ejemplo...",
        )
    with col_env:
        if st.button("Enviar", use_container_width=True, disabled=ejemplo is None):
            elegido = ejemplo

    zona_chat = st.container()

    col_input, col_vaciar = st.columns([5, 1], vertical_alignment="center")
    with col_input:
        pregunta = st.chat_input("Escribe tu pregunta") or elegido
    with col_vaciar:
        if st.button("Vaciar conversación", use_container_width=True):
            st.session_state.historial = []
            pregunta = None

    with zona_chat:
        for turno in st.session_state.historial:
            pintar(turno)

        if pregunta:
            st.session_state.historial.append({"role": "user", "content": pregunta})
            pintar(st.session_state.historial[-1])
            mensajes = [{"role": t["role"], "content": t["content"]} for t in st.session_state.historial]
            with st.chat_message("assistant"), st.spinner("Los agentes están trabajando..."):
                try:
                    r = requests.post(f"{API_URL}/chat", json={"messages": mensajes}, timeout=600)
                    r.raise_for_status()
                    d = r.json()
                    turno = {
                        "role": "assistant",
                        "content": d["answer"],
                        "meta": {"agente": d["agent"], "pasos": d["n_steps"],
                                 "tokens": d["tokens_used"], "fuentes": d["sources"]},
                    }
                except requests.RequestException as exc:
                    turno = {"role": "assistant", "content": f"No he podido contactar con la API: {exc}"}
            st.session_state.historial.append(turno)
            pintar(turno)