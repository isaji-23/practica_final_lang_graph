# CV Booster · Subgrafos + Map-Reduce + Human-in-the-Loop + LangSmith

Agente construido con **LangGraph** que optimiza tu CV frente a una oferta de
empleo concreta, combinando cuatro patrones avanzados:

1. **Subgrafos** (dos, con diseños distintos: uno reusa el estado del padre,
   otro tiene esquema propio con `output_schema` reducido).
2. **Map-reduce** (fan-out dinámico con `Send`: un worker paralelo por sección
   del CV) con **re-map selectivo** (rehacer solo las secciones que el humano
   rechace).
3. **Human-in-the-loop ×2** (`interrupt()`): edición del plan de mejoras y
   veredicto sobre el CV final.
4. **LangSmith**: trazas jerárquicas con tags/metadata por sección y registro
   del **feedback humano** vía SDK (`create_feedback`).

Incluye una **CLI interactiva** con [Rich](https://github.com/Textualize/rich):
banner, renderizado en vivo de cada nodo y paneles para los dos puntos HITL.

---

## ¿Qué hace?

1. Le das tu **CV** (markdown, **PDF** o txt) y una **oferta de empleo**. La
   CLI ofrece un selector con tus ficheros recientes (data/, Descargas,
   Documentos, Escritorio) y admite arrastrar el fichero al terminal. Si el
   CV es un PDF, el nodo `ingesta` reestructura el texto extraído a markdown
   con un LLM (conservando el contenido literal) antes de seccionarlo.
2. El subgrafo `analisis_oferta` destila la oferta en un **perfil objetivo**
   (skills, keywords ATS, seniority) e investiga la empresa en la web
   (en paralelo).
3. El `diagnostico` compara tu CV con el perfil: **score ATS inicial**, gaps
   reales y un **plan de mejoras por sección**.
4. **HITL-1** — el grafo se pausa: apruebas el plan, descartas mejoras o
   añades indicaciones.
5. **MAP** — un `Send` por sección del plan: N instancias paralelas del
   subgrafo `mejorar_seccion` (redactor ↔ crítico ATS, con bucle interno de
   reintento por sección).
6. **REDUCE** — `ensamblar` recompone el CV en su orden original y calcula el
   score final.
7. **HITL-2** — el grafo se pausa: apruebas el CV o pides **rehacer secciones
   concretas con tu guía** (re-map selectivo: solo esas se relanzan).
8. La decisión humana queda registrada en **LangSmith** como feedback adjunto
   al trace.

---

## Cómo funciona el grafo

![Flujo del grafo](img/grafo_flujo.png)



### Subgrafos

| Subgrafo          | Archivo                        | Diseño                                                                  |
|-------------------|--------------------------------|-------------------------------------------------------------------------|
| `analisis_oferta` | `subgraphs/analisis_oferta.py` | Fan-out **estático** (2 analistas ∥) → fan-in `consolidar`. Reusa `CVState`. |
| `mejorar_seccion` | `subgraphs/mejorar_seccion.py` | **Worker del map** (lo instancia `Send`). Esquema PROPIO (`SeccionState`) + `output_schema` reducido. Bucle interno redactor ↔ crítico. |

### Nodos

| Nodo                 | Dónde            | LLM | Qué hace                                                        |
|----------------------|------------------|-----|------------------------------------------------------------------|
| `ingesta`            | padre            | (sí)| Parsea el CV (`## sección`). Si llega sin encabezados (PDF/txt plano), un LLM lo reestructura a markdown primero. |
| `extraer_requisitos` | analisis_oferta  | sí  | Oferta → `RequisitosOferta` (estructurado, keywords ATS).       |
| `investigar_empresa` | analisis_oferta  | sí  | Búsqueda web (Tavily/simulada) → 3 bullets de contexto.         |
| `consolidar`         | analisis_oferta  | no  | Fan-in: merge en `perfil_objetivo`.                             |
| `diagnostico`        | padre            | sí  | CV vs perfil → `PlanMejoras` (score, gaps, plan por sección).   |
| `revisar_plan`       | padre            | no  | **HITL-1**: `interrupt()`; aplica la edición humana del plan.   |
| `redactor`           | mejorar_seccion  | sí  | Reescribe SU sección (keywords ATS, guía humana, feedback).     |
| `critico_ats`        | mejorar_seccion  | sí  | `VeredictoATS` estructurado; cierra el bucle o pide reintento.  |
| `ensamblar`          | padre            | no  | **REDUCE**: recompone el CV + media de scores.                  |
| `revision_final`     | padre            | no  | **HITL-2**: `interrupt()`; aprobar o rehacer secciones.         |
| `registrar_feedback` | padre            | no  | LangSmith `create_feedback` sobre el trace raíz.                |

### Estado y reducer del map-reduce

`CVState` (padre, en `tools.py`): entradas, perfil, plan, scores y
`secciones_mejoradas` — la clave del fan-in, con reducer propio
**`merge_por_nombre`**:

- Los N workers paralelos escriben a la vez → fusiona como `operator.add`.
- El **re-map selectivo** reenvía secciones ya hechas → mismo `nombre`
  **reemplaza** la versión anterior (no duplica).
- `update=None` (lo emite `revisar_plan`) → **reset** para una pasada limpia.

`SeccionState` + `SeccionOutput` (worker): el subgrafo trabaja con claves
internas (`borrador`, `intentos`, `feedback_ats`...) que **no tienen reducer**;
si N instancias paralelas las volcaran al padre colisionarían
(`InvalidUpdateError`). El `output_schema` filtra la salida a solo
`secciones_mejoradas`.

### Los dos puntos HITL

| | HITL-1 `revisar_plan` | HITL-2 `revision_final` |
|---|---|---|
| Cuándo | Antes de lanzar el map-reduce | Tras el REDUCE |
| Payload del `interrupt()` | score, gaps, plan de mejoras | CV final, scores, cambios |
| Decisiones | `ok` / `quitar 2,4` / indicación global | `ok` / `rehacer Sección: guía` |
| Efecto | Edita el plan y resetea el acumulado | Aprueba o dispara el re-map selectivo (máx. `MAX_RONDAS_REHACER`) |

### LangSmith

- **Trazas jerárquicas**: con `LANGSMITH_TRACING=true` cada ejecución produce
  un trace con los subgrafos anidados y las N ramas paralelas del map visibles.
- **Tags y metadata**: el trace raíz lleva `tags=["cv-booster"]`; cada llamada
  LLM del worker lleva `seccion:<nombre>` y `metadata={"seccion", "intento"}` —
  en el dashboard puedes filtrar la rama de UNA sección concreta.
- **Feedback humano**: el nodo `registrar_feedback` obtiene el `trace_id` con
  `get_current_run_tree()` y sube `create_feedback(key="aprobacion_humana",
  score=1|0, comment=...)`. En smith.langchain.com el feedback queda adjunto
  al trace: filtrable y agregable (¿qué % de CVs aprueba el humano a la
  primera?).

---

## Archivos

- `tools.py` — estado (`CVState`, `SeccionState`), reducer `merge_por_nombre`,
  esquemas Pydantic, `build_llm` (Azure → Anthropic → OpenAI), `buscar_web`
  (Tavily o simulación), parser del CV, `cargar_documento` (md/txt/PDF vía
  pypdf) y `verificar_langsmith` (chequeo de clave al arranque).
- `subgraphs/` — los dos subgrafos compilados (sin checkpointer; heredan el
  del padre).
- `graph.py` — grafo padre: nodos, los dos `interrupt()`, `fan_out_secciones`
  (MAP), `router_final` (re-map selectivo), `MemorySaver`, feedback LangSmith.
  Expone `app`.
- `cli.py` — REPL Rich (punto de entrada): selector de ficheros (recientes +
  drag&drop), `stream(subgraphs=True)`, render por nodo, paneles HITL, guarda
  el resultado en `output/cv_mejorado.md` **y** `output/cv_mejorado.pdf`
  (render con fpdf2 vía `tools.exportar_pdf`; fuentes DejaVu si están en el
  sistema, Helvetica si no).
- `generate_graph_image.py` — diagrama Mermaid/PNG (con `xray=1`).
- `data/` — CV y oferta de ejemplo para la demo.

---

## Uso

```bash
pip install -r requirements.txt
cp .env.example .env   # rellena tu proveedor LLM y LANGSMITH_*
python cli.py
```

Al arrancar, la CLI **verifica la clave de LangSmith**: si no autentica
(HTTP 403), desactiva el tracing para la sesión y lo avisa una sola vez (en
vez del spam de `Failed to multipart ingest runs` del ingestor en background).

En el selector: `[Enter]` usa los ejemplos de `data/` (un CV deliberadamente
vago frente a una oferta de IA generativa: el diagnóstico saca un score bajo
y un plan jugoso). También hay `data/cv_ejemplo.pdf` para probar la ruta PDF.
Flujo de demo recomendado:

1. En HITL-1 prueba `quitar 3` o escribe una indicación global.
2. Observa el map: paneles paralelos de redactor/crítico por sección (alguna
   sección iterará sola si el crítico la rechaza).
3. En HITL-2 prueba `rehacer Perfil: más directo, 3 líneas` y comprueba que
   SOLO esa sección se relanza.
4. Aprueba y mira en smith.langchain.com el trace + el feedback
   `aprobacion_humana`.

Regenerar el diagrama: `python generate_graph_image.py`.

### Variables de entorno

Proveedor LLM en `.env` (ver `.env.example`), orden de preferencia:
`AZURE_OPENAI_ENDPOINT` → `ANTHROPIC_API_KEY` → `OPENAI_API_KEY`.
Opcionales: `TAVILY_API_KEY` (búsqueda real de empresa; sin ella, simulación) y
`LANGSMITH_*` (trazas + feedback; sin ellas el flujo funciona igual).
