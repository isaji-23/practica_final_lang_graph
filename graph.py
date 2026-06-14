r"""
Grafo LangGraph (padre) del CV Booster: orquesta dos SUBGRAFOS, un MAP-REDUCE
dinámico con re-map selectivo y DOS puntos de human-in-the-loop.

El trabajo pesado vive en subgrafos (paquete `subgraphs/`); este archivo
ENSAMBLA, decide rutas y registra el feedback humano en LangSmith:

    START
      |
      v
   [ingesta]            parsea el CV en cabecera + secciones
      |
      v
   [analisis_oferta]    SUBGRAFO: extraer_requisitos ∥ investigar_empresa
      |                           -> perfil_objetivo
      v
   [diagnostico]        compara CV vs perfil -> PlanMejoras (score, gaps, plan)
      |
      v
   [revisar_plan]       HITL-1: interrupt() -> humano aprueba/edita el plan
      |
      |  fan_out_secciones (MAP: Send × sección del plan)
      v
   [mejorar_seccion]    SUBGRAFO worker × N en paralelo (redactor <-> crítico ATS)
      |
      v
   [ensamblar]          REDUCE: recompone el CV + score final (sin LLM)
      |
      v
   [revision_final]     HITL-2: interrupt() -> aprobar | rehacer secciones
      |
      |  router_final
      +--- rehacer ---> Send × SOLO las secciones señaladas (re-map selectivo,
      |                 vuelve a [mejorar_seccion] -> [ensamblar] -> HITL-2)
      |
      +--- aprobar / rondas agotadas
      v
   [registrar_feedback] LangSmith: create_feedback con la decisión humana
      |
      v
     END

Claves de diseño:
  - El RE-MAP SELECTIVO reutiliza el mismo worker: `router_final` emite `Send`
    solo para las secciones rechazadas; el reducer `merge_por_nombre` REEMPLAZA
    esas secciones en el acumulado (no concatena duplicados).
  - Los `interrupt()` exigen checkpointer: `MemorySaver` aquí; los subgrafos se
    compilan sin él y lo heredan.

Expone `app` (grafo compilado) para la CLI y el generador de diagramas.
"""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from subgraphs import analisis_oferta_subgraph, mejorar_seccion_subgraph
from tools import (
    MAX_RONDAS_REHACER,
    CVState,
    PlanMejoras,
    build_llm,
    extraer_secciones,
)

_llm = build_llm(temperature=0.0)


# ---------------------------------------------------------------------------
# 1. NODOS PROPIOS DEL PADRE
# ---------------------------------------------------------------------------
def ingesta(state: CVState) -> dict:
    """Nodo "ingesta": parsea el CV en cabecera + secciones.

    Ruta rápida (sin LLM): regex sobre los encabezados markdown `## `.

    Ruta de RESCATE (con LLM): si el CV llega SIN encabezados — típico de un
    PDF, donde la extracción de texto pierde la estructura — un LLM lo
    reestructura a markdown con `## Sección` por bloque, conservando el
    contenido literal, y se vuelve a parsear. El markdown reestructurado pasa
    a ser el `cv_original` del resto del flujo (lo leen `diagnostico` y los
    redactores).
    """
    cv = state["cv_original"]
    cabecera, secciones = extraer_secciones(cv)

    if len(secciones) == 1 and secciones[0]["nombre"] == "CV completo":
        # Sin encabezados `## ` (PDF o texto plano): reestructurar con LLM.
        respuesta = _llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Convierte este CV en texto plano a markdown estructurado. "
                        "Reglas ESTRICTAS: 1) La primera línea es '# Nombre' seguida "
                        "de los datos de contacto tal cual. 2) Cada bloque del CV "
                        "(perfil, experiencia, habilidades, formación, proyectos, "
                        "idiomas...) abre con '## Nombre De Sección'. 3) COPIA el "
                        "contenido LITERAL: no resumas, no mejores, no inventes ni "
                        "omitas nada; solo añade la estructura markdown. "
                        "Devuelve SOLO el markdown."
                    )
                ),
                HumanMessage(content=cv),
            ],
            config={"tags": ["ingesta"], "metadata": {"nodo": "reestructurar_cv"}},
        )
        cv = str(respuesta.content).strip()
        cabecera, secciones = extraer_secciones(cv)

    return {
        "cv_original": cv,
        "cabecera": cabecera,
        "secciones": secciones,
        "rondas_rehacer": 0,
        "aprobado": False,
        "secciones_a_rehacer": [],
    }


def diagnostico(state: CVState) -> dict:
    """Nodo "diagnostico": compara el CV con el perfil objetivo.

    LLM con salida estructurada (`PlanMejoras`): score ATS del CV actual,
    gaps reales del candidato y un plan de mejoras POR SECCIÓN. El plan es lo
    que el humano edita en HITL-1 antes de lanzar el map-reduce.
    """
    perfil = state["perfil_objetivo"]
    nombres = [s["nombre"] for s in state["secciones"]]

    plan: PlanMejoras = _llm.with_structured_output(PlanMejoras).invoke(
        [
            SystemMessage(
                content=(
                    "Eres un consultor de carrera experto en filtros ATS. Compara "
                    "el CV con el perfil que busca la oferta y produce: un score "
                    "ATS honesto del CV ACTUAL, los gaps reales del candidato y un "
                    "plan de mejoras por sección. Usa EXCLUSIVAMENTE estos nombres "
                    f"de sección: {nombres}. Solo incluye secciones que necesiten "
                    "mejora. No propongas inventar experiencia."
                )
            ),
            HumanMessage(
                content=(
                    f"PERFIL OBJETIVO (de la oferta):\n{perfil}\n\n"
                    f"CV ACTUAL:\n{state['cv_original']}"
                )
            ),
        ],
        config={"tags": ["diagnostico"], "metadata": {"secciones_cv": nombres}},
    )

    # Defensivo: descarta mejoras de secciones que no existen en el CV.
    mejoras = [m.model_dump() for m in plan.mejoras if m.seccion in nombres]
    return {
        "score_inicial": plan.score_inicial,
        "gaps": plan.gaps,
        "plan_mejoras": mejoras,
    }


def revisar_plan(state: CVState) -> dict:
    """Nodo "revisar_plan": HITL-1, el humano edita el plan de mejoras.

    `interrupt(payload)` detiene el grafo y devuelve `payload` a la CLI. Al
    reanudar con `Command(resume=valor)` el nodo SE RE-EJECUTA desde el inicio
    y esta vez `interrupt(...)` devuelve `valor` (la decisión del humano).

    Decisiones admitidas (dict de la CLI):
      - {"accion": "ok"}                          -> plan tal cual.
      - {"accion": "editar", "quitar": [2, 4],     -> descarta mejoras por nº
         "extra": "texto"}                            y/o añade indicación global.

    Devuelve también `secciones_mejoradas: None`: el reducer `merge_por_nombre`
    lo interpreta como RESET (pasada nueva y limpia del map-reduce).
    """
    decision = interrupt(
        {
            "tipo": "revision_plan",
            "mensaje": (
                "Diagnóstico listo. Revisa el plan de mejoras antes de lanzar "
                "la reescritura paralela de secciones."
            ),
            "score_inicial": state["score_inicial"],
            "gaps": state["gaps"],
            "plan": state["plan_mejoras"],
        }
    )

    plan = list(state["plan_mejoras"])
    if isinstance(decision, dict) and decision.get("accion") == "editar":
        # `quitar`: índices 1-based de la tabla que mostró la CLI.
        quitar = {int(i) for i in decision.get("quitar", [])}
        plan = [m for i, m in enumerate(plan, 1) if i not in quitar]
        # `extra`: indicación global del humano -> se añade a TODAS las mejoras.
        extra = str(decision.get("extra", "")).strip()
        if extra:
            plan = [
                {**m, "acciones": m["acciones"] + [f"Indicación del candidato: {extra}"]}
                for m in plan
            ]

    return {"plan_mejoras": plan, "secciones_mejoradas": None}


def ensamblar(state: CVState) -> dict:
    """Nodo "ensamblar": el REDUCE del map-reduce. SIN LLM.

    Recompone el CV en el ORDEN original: para cada sección usa la versión
    mejorada si existe (vino del map) o la original si no estaba en el plan.
    El score final es la media de los scores ATS por sección mejorada.
    """
    mejoradas = {s["nombre"]: s for s in state["secciones_mejoradas"]}

    partes = [state["cabecera"]] if state["cabecera"] else []
    for seccion in state["secciones"]:
        contenido = mejoradas.get(seccion["nombre"], seccion)["contenido"]
        partes.append(f"## {seccion['nombre']}\n\n{contenido}")
    cv_final = "\n\n".join(partes)

    scores = [s["score"] for s in state["secciones_mejoradas"]]
    score_final = round(sum(scores) / len(scores)) if scores else state["score_inicial"]
    return {"cv_final": cv_final, "score_final": score_final}


def revision_final(state: CVState) -> dict:
    """Nodo "revision_final": HITL-2, veredicto humano sobre el CV final.

    Decisiones admitidas (dict de la CLI):
      - {"accion": "aprobar"}
      - {"accion": "rehacer",
         "secciones": [{"nombre": "Experiencia", "guia": "más métricas"}, ...]}

    El "rehacer" dispara el RE-MAP SELECTIVO (ver `router_final`), acotado a
    `MAX_RONDAS_REHACER` rondas; agotadas, se cierra con aprobado=False (queda
    registrado así en el feedback de LangSmith).
    """
    decision = interrupt(
        {
            "tipo": "revision_final",
            "mensaje": "CV reescrito. Revisa el resultado final.",
            "cv_final": state["cv_final"],
            "score_inicial": state["score_inicial"],
            "score_final": state["score_final"],
            "secciones_mejoradas": state["secciones_mejoradas"],
            "ronda": state["rondas_rehacer"],
        }
    )

    accion = decision.get("accion", "aprobar") if isinstance(decision, dict) else "aprobar"
    if accion == "rehacer":
        if state["rondas_rehacer"] >= MAX_RONDAS_REHACER:
            # Red de seguridad: sin rondas, se cierra SIN aprobación humana.
            return {"aprobado": False, "secciones_a_rehacer": []}
        # Valida nombres contra las secciones reales del CV.
        nombres = {s["nombre"] for s in state["secciones"]}
        pedidas = [
            s for s in decision.get("secciones", []) if s.get("nombre") in nombres
        ]
        if pedidas:
            return {
                "secciones_a_rehacer": pedidas,
                "rondas_rehacer": state["rondas_rehacer"] + 1,
                "aprobado": False,
            }
    return {"aprobado": True, "secciones_a_rehacer": []}


def registrar_feedback(state: CVState) -> dict:
    """Nodo "registrar_feedback": sube la decisión humana a LangSmith.

    Usa el SDK (`Client.create_feedback`) sobre el `trace_id` de la ejecución
    actual (obtenido con `get_current_run_tree` DENTRO del trace). En el
    dashboard, el feedback `aprobacion_humana` queda adjunto al trace raíz:
    filtrable, agregable y correlacionable con los tags/metadata de los nodos.

    Si LangSmith no está configurado, degrada con gracia (no rompe el flujo).
    """
    if not os.getenv("LANGSMITH_API_KEY"):
        return {}
    try:
        from langsmith import Client
        from langsmith.run_helpers import get_current_run_tree

        run_tree = get_current_run_tree()
        if run_tree is None:
            return {}
        Client().create_feedback(
            run_tree.trace_id,
            key="aprobacion_humana",
            score=1.0 if state["aprobado"] else 0.0,
            comment=(
                f"Score ATS {state['score_inicial']} -> {state['score_final']}. "
                f"Rondas de rehacer: {state['rondas_rehacer']}. "
                f"Aprobado por el humano: {state['aprobado']}."
            ),
        )
    except Exception:
        # La observabilidad nunca debe tumbar la ejecución.
        pass
    return {}


# ---------------------------------------------------------------------------
# 2. BORDES CONDICIONALES (MAP dinámico y re-map selectivo)
# ---------------------------------------------------------------------------
def fan_out_secciones(state: CVState) -> list[Send] | Literal["ensamblar"]:
    """Tras HITL-1: el MAP. Un `Send` por sección del plan aprobado.

    Cada `Send` instancia el subgrafo `mejorar_seccion` con SU payload (la
    sección + sus acciones + el perfil objetivo): N secciones -> N workers en
    paralelo en el mismo superstep. Si el humano vació el plan, no hay nada
    que mapear y se salta directo al ensamblado (CV sin cambios).
    """
    contenidos = {s["nombre"]: s["contenido"] for s in state["secciones"]}
    sends = [
        Send(
            "mejorar_seccion",
            {
                "seccion": {
                    "nombre": m["seccion"],
                    "contenido": contenidos[m["seccion"]],
                    "acciones": m["acciones"],
                    "guia": "",
                },
                "perfil_objetivo": state["perfil_objetivo"],
            },
        )
        for m in state["plan_mejoras"]
    ]
    return sends or "ensamblar"


def router_final(state: CVState) -> list[Send] | Literal["registrar_feedback"]:
    """Tras HITL-2: cerrar o RE-MAP SELECTIVO.

    Si el humano aprobó (o se agotaron las rondas) -> registrar feedback y END.
    Si pidió rehacer -> un `Send` por sección señalada, PARTIENDO de la versión
    ya mejorada (no de la original) y con la guía humana como instrucción
    prioritaria. El reducer `merge_por_nombre` reemplazará solo esas secciones.
    """
    if state["aprobado"] or not state["secciones_a_rehacer"]:
        return "registrar_feedback"

    mejoradas = {s["nombre"]: s["contenido"] for s in state["secciones_mejoradas"]}
    originales = {s["nombre"]: s["contenido"] for s in state["secciones"]}
    acciones_plan = {m["seccion"]: m["acciones"] for m in state["plan_mejoras"]}
    return [
        Send(
            "mejorar_seccion",
            {
                "seccion": {
                    "nombre": p["nombre"],
                    # Itera sobre la mejor versión disponible.
                    "contenido": mejoradas.get(p["nombre"], originales[p["nombre"]]),
                    "acciones": acciones_plan.get(p["nombre"], []),
                    "guia": p.get("guia", ""),
                },
                "perfil_objetivo": state["perfil_objetivo"],
            },
        )
        for p in state["secciones_a_rehacer"]
    ]


# ---------------------------------------------------------------------------
# 3. CONSTRUCCIÓN DEL GRAFO PADRE
# ---------------------------------------------------------------------------
graph = StateGraph(CVState)

# Nodos propios.
graph.add_node("ingesta", ingesta)
graph.add_node("diagnostico", diagnostico)
graph.add_node("revisar_plan", revisar_plan)
graph.add_node("ensamblar", ensamblar)
graph.add_node("revision_final", revision_final)
graph.add_node("registrar_feedback", registrar_feedback)
# Subgrafos compilados añadidos como nodo.
graph.add_node("analisis_oferta", analisis_oferta_subgraph)
graph.add_node("mejorar_seccion", mejorar_seccion_subgraph)

# Tramo secuencial inicial.
graph.add_edge(START, "ingesta")
graph.add_edge("ingesta", "analisis_oferta")
graph.add_edge("analisis_oferta", "diagnostico")
graph.add_edge("diagnostico", "revisar_plan")
# MAP (fan-out dinámico) tras la aprobación humana del plan.
graph.add_conditional_edges(
    "revisar_plan", fan_out_secciones, ["mejorar_seccion", "ensamblar"]
)
# FAN-IN: todas las instancias del worker convergen en el REDUCE.
graph.add_edge("mejorar_seccion", "ensamblar")
graph.add_edge("ensamblar", "revision_final")
# Cierre o re-map selectivo tras la revisión humana final.
graph.add_conditional_edges(
    "revision_final", router_final, ["mejorar_seccion", "registrar_feedback"]
)
graph.add_edge("registrar_feedback", END)

# Compilación. El `checkpointer` (MemorySaver) es OBLIGATORIO para que los dos
# `interrupt()` puedan pausar/reanudar: guarda el estado en cada superstep,
# indexado por el `thread_id` que pasa la CLI. Se propaga a los subgrafos.
app = graph.compile(checkpointer=MemorySaver())
