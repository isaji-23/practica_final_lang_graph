r"""
Subgrafo "mejorar_seccion": WORKER del map-reduce, con bucle de autocrítica.

El grafo padre hace fan-out DINÁMICO con `Send`: una instancia de ESTE subgrafo
por sección del CV (N secciones -> N instancias en paralelo). Cada instancia
reescribe SU sección y la somete a un crítico ATS antes de devolverla.

Estructura interna (de cada instancia):

    START
      |
      v
   [redactor]  <-------------------+
      reescribe la sección con     |  feedback_ats
      keywords ATS + acciones      |  (bucle, máx. MAX_INTENTOS_SECCION)
      del plan + guía humana       |
      |                            |
      v                            |
   [critico_ats] --- score bajo ---+
      |
      | aprobada (o intentos agotados)
      v
     END   ->  emite {"secciones_mejoradas": [<sección final>]}

DOS diferencias clave con los subgrafos de la práctica anterior:

1. ESQUEMA PROPIO + `output_schema`: este subgrafo NO reusa el estado del
   padre. Usa `SeccionState` (claves de trabajo: borrador, intentos, ...) y se
   compila con `output_schema=SeccionOutput`, de modo que al padre SOLO llega
   `secciones_mejoradas`. Imprescindible: N instancias paralelas volcando
   `borrador` (sin reducer) al padre colisionarían (InvalidUpdateError).

2. BUCLE INTERNO: el ciclo redactor <-> crítico vive DENTRO del worker, no en
   el padre. Cada sección itera por su cuenta, en paralelo con las demás.

Entrada (payload del `Send`): `seccion` ({"nombre", "contenido", "acciones",
"guia"}) y `perfil_objetivo`. Salida: `secciones_mejoradas` (lista de 1; el
reducer `merge_por_nombre` del padre fusiona las ramas).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from tools import (
    MAX_INTENTOS_SECCION,
    SCORE_APROBADO,
    SeccionOutput,
    SeccionRedactada,
    SeccionState,
    VeredictoATS,
    build_llm,
)

# Redactor con algo de temperatura (reescribir pide variedad léxica);
# crítico determinista (juzgar pide consistencia).
_redactor_llm = build_llm(temperature=0.4)
_critico_llm = build_llm(temperature=0.0)


# ---------------------------------------------------------------------------
# NODOS
# ---------------------------------------------------------------------------
def redactor(state: SeccionState) -> dict:
    """Nodo "redactor": reescribe la sección orientada a la oferta.

    Insumos: contenido original, acciones del plan (aprobadas por el humano en
    HITL-1), keywords ATS del perfil objetivo, guía humana de HITL-2 (si esta
    instancia viene de un "rehacer") y feedback del crítico (si es reintento
    del bucle interno). Salida estructurada `SeccionRedactada` (contenido +
    resumen de cambios).
    """
    seccion = state["seccion"]
    perfil = state["perfil_objetivo"]
    intento = state.get("intentos", 0) + 1

    encargo = (
        f"SECCIÓN DEL CV: «{seccion['nombre']}»\n\n"
        f"CONTENIDO ACTUAL:\n{seccion['contenido']}\n\n"
        f"PUESTO OBJETIVO: {perfil.get('puesto', '')} ({perfil.get('seniority', '')})\n"
        f"KEYWORDS ATS A CUBRIR (las que apliquen con veracidad): "
        f"{', '.join(perfil.get('keywords_ats', []))}\n"
        f"SOBRE LA EMPRESA:\n{perfil.get('notas_empresa', '')}\n\n"
        f"ACCIONES DE MEJORA APROBADAS:\n- "
        + "\n- ".join(seccion.get("acciones", ["Mejora general orientada a la oferta."]))
    )
    # Guía humana del re-map selectivo (HITL-2): manda sobre todo lo demás.
    if seccion.get("guia"):
        encargo += f"\n\nINSTRUCCIÓN PRIORITARIA DEL CANDIDATO:\n{seccion['guia']}"
    # Feedback del crítico ATS (bucle interno): corrige lo señalado.
    if state.get("feedback_ats"):
        encargo += f"\n\nFEEDBACK DEL CRÍTICO ATS (corrígelo):\n{state['feedback_ats']}"

    resultado: SeccionRedactada = _redactor_llm.with_structured_output(
        SeccionRedactada
    ).invoke(
        [
            SystemMessage(
                content=(
                    "Eres un experto en redacción de CVs y filtros ATS. Reescribe "
                    "la sección para maximizar su encaje con la oferta: incorpora "
                    "keywords ATS donde sea VERAZ hacerlo, usa verbos de acción, "
                    "cuantifica logros (si el original no da cifras, reformula para "
                    "destacar el impacto SIN inventar números). PROHIBIDO inventar "
                    "experiencia, títulos o tecnologías que el original no respalde. "
                    "Mantén el idioma del CV original y el formato markdown."
                )
            ),
            HumanMessage(content=encargo),
        ],
        # Tags/metadata por sección e intento: en LangSmith permiten filtrar la
        # traza de UNA rama concreta del map-reduce.
        config={
            "tags": ["map-reduce", f"seccion:{seccion['nombre']}"],
            "metadata": {"seccion": seccion["nombre"], "intento": intento},
        },
    )
    return {
        "borrador": resultado.contenido,
        "cambios": resultado.cambios,
        "intentos": intento,
    }


def critico_ats(state: SeccionState) -> dict:
    """Nodo "critico_ats": juzga la sección reescrita (salida estructurada).

    Si aprueba (o se agotan los intentos) cierra el bucle: emite la sección
    final por `secciones_mejoradas` y levanta `seccion_lista`. Si no, deja el
    feedback en `feedback_ats` para que el redactor reintente.
    """
    seccion = state["seccion"]
    perfil = state["perfil_objetivo"]

    veredicto: VeredictoATS = _critico_llm.with_structured_output(VeredictoATS).invoke(
        [
            SystemMessage(
                content=(
                    "Eres un filtro ATS estricto. Evalúa la sección de CV frente a "
                    "la oferta: cobertura de keywords, verbos de acción, logros "
                    f"cuantificados, claridad. Aprueba solo si score >= {SCORE_APROBADO}. "
                    "Si rechazas, di EXACTAMENTE qué falta (keywords ausentes, "
                    "frases vagas). Penaliza también el keyword-stuffing inverosímil."
                )
            ),
            HumanMessage(
                content=(
                    f"PUESTO: {perfil.get('puesto', '')}\n"
                    f"KEYWORDS ATS: {', '.join(perfil.get('keywords_ats', []))}\n\n"
                    f"SECCIÓN «{seccion['nombre']}» REESCRITA:\n{state['borrador']}"
                )
            ),
        ],
        config={
            "tags": ["map-reduce", f"seccion:{seccion['nombre']}"],
            "metadata": {"seccion": seccion["nombre"], "intento": state["intentos"]},
        },
    )

    aprobada = veredicto.aprobado or veredicto.score >= SCORE_APROBADO
    agotado = state["intentos"] >= MAX_INTENTOS_SECCION
    if aprobada or agotado:
        # Cierra el bucle: la sección sale del subgrafo hacia el padre.
        return {
            "seccion_lista": True,
            "secciones_mejoradas": [
                {
                    "nombre": seccion["nombre"],
                    "contenido": state["borrador"],
                    "cambios": state.get("cambios", []),
                    "score": veredicto.score,
                    "intentos": state["intentos"],
                    "aprobada_por_critico": aprobada,
                }
            ],
        }
    # Rechazada y quedan intentos: feedback para el redactor.
    return {"seccion_lista": False, "feedback_ats": veredicto.feedback}


# ---------------------------------------------------------------------------
# ROUTER DEL BUCLE INTERNO
# ---------------------------------------------------------------------------
def router_bucle(state: SeccionState) -> Literal["redactor", "__end__"]:
    """Tras el crítico: ¿cerrar (sección lista) o reintentar (redactor)?"""
    if state.get("seccion_lista"):
        return END
    return "redactor"


# ---------------------------------------------------------------------------
# CONSTRUCCIÓN DEL SUBGRAFO
# ---------------------------------------------------------------------------
# `output_schema=SeccionOutput`: al padre solo llega `secciones_mejoradas`
# (ver razonamiento en el docstring del módulo).
_sg = StateGraph(SeccionState, output_schema=SeccionOutput)
_sg.add_node("redactor", redactor)
_sg.add_node("critico_ats", critico_ats)

_sg.add_edge(START, "redactor")
_sg.add_edge("redactor", "critico_ats")
# Bucle interno: el crítico decide si reintentar o cerrar.
_sg.add_conditional_edges(
    "critico_ats", router_bucle, {"redactor": "redactor", END: END}
)

# Sin checkpointer: el grafo padre lo propaga.
mejorar_seccion_subgraph = _sg.compile()
