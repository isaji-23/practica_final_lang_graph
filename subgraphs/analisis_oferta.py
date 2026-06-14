r"""
Subgrafo "analisis_oferta": fan-out ESTÁTICO de dos analistas en paralelo.

Recibe el texto de la oferta y produce el `perfil_objetivo`: qué busca la
empresa (skills, keywords ATS, seniority) y cómo es (cultura, contexto).

Estructura interna:

    START
      |------------------------------+
      v                              v
   [extraer_requisitos]      [investigar_empresa]     <- PARALELO (2 edges
      LLM estructurado          buscar_web + LLM          cableados en build-time)
      (RequisitosOferta)        (resumen 3 bullets)
      |                              |
      +------------> [consolidar] <--+                 <- fan-in
                       (sin LLM: fusiona ambos
                        en perfil_objetivo)
                            |
                            v
                           END

A diferencia del map-reduce del padre (fan-out DINÁMICO con `Send`, una rama
por sección decidida en runtime), aquí las ramas son FIJAS: siempre las mismas
dos, cableadas con `add_edge`. Cada rama escribe SU PROPIA clave (`requisitos`
e `info_empresa`), así que no hay colisión y no hacen falta reducers.

Reusa `CVState` (claves compartidas con el padre: lee `oferta`, escribe
`requisitos`, `info_empresa` y `perfil_objetivo`). Se compila SIN checkpointer:
el del padre se propaga.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from tools import CVState, RequisitosOferta, build_llm, buscar_web

# LLM compartido por los nodos del subgrafo (se construye una vez).
_llm = build_llm(temperature=0.0)


# ---------------------------------------------------------------------------
# NODOS
# ---------------------------------------------------------------------------
def extraer_requisitos(state: CVState) -> dict:
    """Nodo "extraer_requisitos": destila la oferta a requisitos estructurados.

    LLM con salida estructurada (`RequisitosOferta`): puesto, seniority,
    skills imprescindibles/deseables y las keywords EXACTAS que un filtro ATS
    buscaría. Estas keywords son el insumo principal del redactor del
    map-reduce (las inyectará en las secciones del CV).
    """
    extractor = _llm.with_structured_output(RequisitosOferta)
    requisitos: RequisitosOferta = extractor.invoke(
        [
            SystemMessage(
                content=(
                    "Eres un analista de ofertas de empleo. Extrae del texto los "
                    "requisitos del puesto. Distingue lo IMPRESCINDIBLE (la oferta "
                    "lo exige) de lo DESEABLE (lo valora). En keywords_ats pon los "
                    "términos LITERALES de la oferta que un filtro automático de "
                    "CVs buscaría: tecnologías, metodologías, certificaciones."
                )
            ),
            HumanMessage(content=f"OFERTA DE EMPLEO:\n\n{state['oferta']}"),
        ],
        # Tags/metadata visibles en la traza de LangSmith.
        config={"tags": ["analisis-oferta"], "metadata": {"nodo": "extraer_requisitos"}},
    )
    return {"requisitos": requisitos.model_dump()}


def investigar_empresa(state: CVState) -> dict:
    """Nodo "investigar_empresa": contexto de la empresa vía búsqueda web.

    Corre EN PARALELO con `extraer_requisitos` (fan-out estático). Busca la
    empresa en la web (Tavily real o simulación) y resume en 3 bullets lo
    relevante para adaptar el CV (cultura, stack, qué valoran).
    """
    # Primera línea de la oferta como aproximación a "empresa + puesto".
    primera_linea = state["oferta"].strip().splitlines()[0]
    resultados = buscar_web(f"empresa cultura stack tecnológico {primera_linea}")

    resumen = _llm.invoke(
        [
            SystemMessage(
                content=(
                    "Resume en EXACTAMENTE 3 bullets qué debe saber un candidato "
                    "sobre esta empresa para adaptar su CV: cultura, stack, qué "
                    "valoran. Solo los bullets, sin introducción."
                )
            ),
            HumanMessage(content=f"RESULTADOS DE BÚSQUEDA:\n\n{resultados}"),
        ],
        config={"tags": ["analisis-oferta"], "metadata": {"nodo": "investigar_empresa"}},
    )
    return {"info_empresa": str(resumen.content)}


def consolidar(state: CVState) -> dict:
    """Nodo "consolidar": fan-in del subgrafo. SIN LLM.

    Fusiona los requisitos estructurados y el contexto de empresa en el
    `perfil_objetivo` que consumirán `diagnostico` y los redactores del
    map-reduce. No toda síntesis necesita un LLM: aquí basta un merge.
    """
    perfil = dict(state["requisitos"])
    perfil["notas_empresa"] = state["info_empresa"]
    return {"perfil_objetivo": perfil}


# ---------------------------------------------------------------------------
# CONSTRUCCIÓN DEL SUBGRAFO
# ---------------------------------------------------------------------------
_sg = StateGraph(CVState)
_sg.add_node("extraer_requisitos", extraer_requisitos)
_sg.add_node("investigar_empresa", investigar_empresa)
_sg.add_node("consolidar", consolidar)

# Fan-out ESTÁTICO: dos edges desde START = dos ramas paralelas fijas.
_sg.add_edge(START, "extraer_requisitos")
_sg.add_edge(START, "investigar_empresa")
# Fan-in: ambas ramas convergen en `consolidar` (espera a las dos).
_sg.add_edge("extraer_requisitos", "consolidar")
_sg.add_edge("investigar_empresa", "consolidar")
_sg.add_edge("consolidar", END)

# Sin checkpointer: el grafo padre lo propaga.
analisis_oferta_subgraph = _sg.compile()
