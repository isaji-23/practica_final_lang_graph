r"""
Elementos compartidos del agente CV Booster.

Contiene los componentes que comparten el grafo padre, los subgrafos y la CLI:
  - Carga de entorno (.env) y silenciado de warnings cosméticos.
  - Constantes de control (`MAX_INTENTOS_SECCION`, `MAX_RONDAS_REHACER`, ...).
  - `merge_por_nombre` : reducer del map-reduce (fan-in por nombre de sección).
  - `CVState`          : estado del grafo padre.
  - `SeccionState`     : estado propio del subgrafo `mejorar_seccion`.
  - Esquemas Pydantic de salida estructurada (`RequisitosOferta`,
    `PlanMejoras`, `SeccionRedactada`, `VeredictoATS`).
  - `build_llm`        : factoría de chat model (Azure / Anthropic / OpenAI).
  - `buscar_web`       : búsqueda web (Tavily real o simulada) para investigar
    la empresa de la oferta.
  - `extraer_secciones`: parser del CV markdown en secciones (`## titulo`).
  - `cargar_documento` : lee un fichero de CV/oferta (markdown, txt o PDF).
  - `exportar_pdf`     : renderiza el CV final (markdown) a PDF con fpdf2.
  - `verificar_langsmith`: comprueba la clave de LangSmith al arrancar y
    desactiva el tracing si no es válida (evita el spam de errores 403).
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Annotated, TypedDict

# Silencia el UserWarning cosmético de Pydantic al serializar las salidas
# estructuradas (with_structured_output). No afecta el resultado.
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# Carga variables desde un archivo .env si python-dotenv está instalado.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# CONSTANTES DE CONTROL
# ---------------------------------------------------------------------------
# Tope de reintentos del bucle interno redactor <-> crítico ATS (por sección).
MAX_INTENTOS_SECCION = 2

# Tope de rondas de "rehacer secciones" que puede pedir el humano en HITL-2
# (red de seguridad anti-bucle-infinito del re-map selectivo).
MAX_RONDAS_REHACER = 3

# Score ATS (0-100) a partir del cual el crítico aprueba una sección.
SCORE_APROBADO = 70


# ---------------------------------------------------------------------------
# REDUCER PERSONALIZADO DEL MAP-REDUCE (`secciones_mejoradas`)
# ---------------------------------------------------------------------------
def merge_por_nombre(
    current: list[dict] | None, update: list[dict] | None
) -> list[dict]:
    """Reducer de `secciones_mejoradas`: fan-in del map-reduce POR NOMBRE.

    Los workers (instancias del subgrafo `mejorar_seccion`) corren EN PARALELO
    (fan-out con `Send`) y todos escriben `secciones_mejoradas`, así que hay
    que FUSIONAR sus resultados (como haría `operator.add`).

    Pero este flujo tiene además un RE-MAP SELECTIVO: en HITL-2 el humano puede
    pedir rehacer SOLO algunas secciones. Esas ramas nuevas deben REEMPLAZAR la
    versión anterior de su sección (no acumularse junto a ella). Por eso el
    merge es por `nombre` de sección: nombre nuevo -> se añade; nombre repetido
    -> la versión nueva pisa a la vieja.

    `update is None` es la señal de RESET (la emite `revisar_plan` al arrancar
    una pasada completa nueva): vacía el acumulado de la ronda anterior.
    """
    if update is None:
        return []
    fusion = {s["nombre"]: s for s in (current or [])}
    for s in update:
        fusion[s["nombre"]] = s
    return list(fusion.values())


# ---------------------------------------------------------------------------
# 1. ESTADO DEL GRAFO PADRE
# ---------------------------------------------------------------------------
class CVState(TypedDict):
    """Estado compartido entre los nodos del grafo padre.

    Cada nodo recibe el estado y devuelve un dict con SOLO las claves que
    cambia; LangGraph lo fusiona según el reducer de cada clave (sin reducer =
    el valor nuevo sobrescribe).
    """

    # Entradas del usuario. Se fijan en `ingesta` y no cambian.
    cv_original: str
    oferta: str

    # Cabecera del CV (nombre + contacto, lo anterior a la primera `## `).
    # No se mejora; se conserva tal cual para el reensamblado.
    cabecera: str

    # Secciones parseadas del CV: [{"nombre": str, "contenido": str}, ...].
    # Conserva el ORDEN original (lo usa `ensamblar` para recomponer el CV).
    secciones: list[dict]

    # --- Claves del subgrafo `analisis_oferta` ------------------------------
    # `requisitos` e `info_empresa` las escriben DOS nodos EN PARALELO dentro
    # del subgrafo, pero cada nodo escribe SU clave -> sin colisión, sin reducer.
    requisitos: dict
    info_empresa: str
    # Salida consolidada del subgrafo: puesto, skills, keywords ATS, seniority.
    perfil_objetivo: dict

    # --- Diagnóstico y plan (HITL-1) ----------------------------------------
    score_inicial: int  # Score ATS del CV original (0-100).
    gaps: list[str]  # Carencias detectadas frente a la oferta.
    # Plan de mejoras editable por el humano: [{"seccion", "acciones"}, ...].
    plan_mejoras: list[dict]

    # --- Claves del MAP-REDUCE ----------------------------------------------
    # Payload inyectado vía `Send` a cada instancia del subgrafo worker (no se
    # escribe en paralelo: cada rama tiene el suyo). Sin reducer.
    seccion: dict

    # Resultados del MAP. CLAVE COMPARTIDA por los workers en paralelo ->
    # NECESITA reducer (`merge_por_nombre`): fusiona ramas, reemplaza por
    # nombre en el re-map selectivo y permite reset por pasada.
    secciones_mejoradas: Annotated[list[dict], merge_por_nombre]

    # --- REDUCE y revisión final (HITL-2) ------------------------------------
    cv_final: str  # CV reensamblado en markdown.
    score_final: int  # Media de los scores ATS por sección.
    # Re-map selectivo: [{"nombre", "guia"}, ...] que pidió rehacer el humano.
    secciones_a_rehacer: list[dict]
    rondas_rehacer: int  # Rondas de rehacer consumidas (tope MAX_RONDAS_REHACER).
    aprobado: bool  # Decisión humana final (la registra LangSmith).


# ---------------------------------------------------------------------------
# 2. ESTADO PROPIO DEL SUBGRAFO `mejorar_seccion`
# ---------------------------------------------------------------------------
# A diferencia de la práctica anterior (subgrafos que REUSABAN el estado del
# padre), este subgrafo define su PROPIO esquema con un `output_schema`
# reducido. Motivo: N instancias corren EN PARALELO (una por `Send`) y sus
# claves de trabajo (`borrador`, `intentos`, ...) NO tienen reducer; si se
# volcaran al padre al hacer fan-in, colisionarían (InvalidUpdateError:
# "Can receive only one value per step"). Con `output_schema` el subgrafo solo
# emite `secciones_mejoradas`, cuyo reducer sí sabe fusionar ramas paralelas.
class SeccionState(TypedDict):
    """Estado interno de UNA instancia del worker `mejorar_seccion`."""

    # Payload del `Send`: {"nombre", "contenido", "acciones", "guia"}.
    seccion: dict
    # Contexto de la oferta (keywords ATS, skills) que usa el redactor.
    perfil_objetivo: dict
    # Bucle interno redactor <-> crítico.
    borrador: str  # Última reescritura de la sección.
    cambios: list[str]  # Resumen de cambios que declara el redactor.
    feedback_ats: str  # Feedback del crítico si rechaza (lo lee el redactor).
    intentos: int  # Reescrituras consumidas (tope MAX_INTENTOS_SECCION).
    seccion_lista: bool  # Señal del crítico para que el router cierre el bucle.
    # Única clave que sale al padre (ver SeccionOutput).
    secciones_mejoradas: Annotated[list[dict], merge_por_nombre]


class SeccionOutput(TypedDict):
    """Esquema de SALIDA del subgrafo: filtra qué claves ve el padre."""

    secciones_mejoradas: Annotated[list[dict], merge_por_nombre]


# ---------------------------------------------------------------------------
# 3. ESQUEMAS DE SALIDA ESTRUCTURADA (Pydantic)
# ---------------------------------------------------------------------------
# Se pasan a `llm.with_structured_output(...)`: obligan al LLM a devolver
# EXACTAMENTE estos campos (no texto libre). Las `description` de cada Field
# se envían al modelo como guía.
class RequisitosOferta(BaseModel):
    """Requisitos que el subgrafo `analisis_oferta` extrae de la oferta."""

    puesto: str = Field(description="Título del puesto ofertado.")
    seniority: str = Field(
        description="Nivel pedido: junior, mid, senior, lead... según la oferta."
    )
    skills_imprescindibles: list[str] = Field(
        description="Habilidades/tecnologías que la oferta marca como requisito."
    )
    skills_deseables: list[str] = Field(
        description="Habilidades/tecnologías que la oferta valora pero no exige."
    )
    keywords_ats: list[str] = Field(
        description=(
            "10-15 palabras clave EXACTAS de la oferta que un filtro ATS "
            "buscaría en el CV (tecnologías, metodologías, certificaciones)."
        )
    )


class MejoraSeccion(BaseModel):
    """Una entrada del plan de mejoras: qué tocar en UNA sección del CV."""

    seccion: str = Field(
        description="Nombre EXACTO de la sección del CV a mejorar (de la lista dada)."
    )
    acciones: list[str] = Field(
        description=(
            "2-4 acciones concretas de mejora para esa sección: keywords a "
            "incorporar, logros a cuantificar, vaguedades a reescribir."
        )
    )


class PlanMejoras(BaseModel):
    """Diagnóstico del CV frente a la oferta + plan de mejoras por sección."""

    score_inicial: int = Field(
        description=(
            "Score ATS estimado (0-100) del CV ACTUAL frente a la oferta: "
            "cobertura de keywords, cuantificación de logros, claridad."
        )
    )
    gaps: list[str] = Field(
        description=(
            "Carencias del candidato frente a la oferta que el CV no puede "
            "maquillar (skills que faltan de verdad). Honesto y breve."
        )
    )
    mejoras: list[MejoraSeccion] = Field(
        description="Plan de mejoras: una entrada por sección del CV que lo necesite."
    )


class SeccionRedactada(BaseModel):
    """Salida del redactor: la sección reescrita + qué cambió."""

    contenido: str = Field(
        description=(
            "La sección reescrita en markdown (SIN el encabezado '## ...'; "
            "solo el cuerpo). Mantén la veracidad: no inventes experiencia."
        )
    )
    cambios: list[str] = Field(
        description="2-4 bullets resumiendo qué se cambió y por qué."
    )


class VeredictoATS(BaseModel):
    """Veredicto del crítico ATS sobre una sección reescrita."""

    score: int = Field(
        description=(
            "Score ATS (0-100) de la sección reescrita frente a la oferta: "
            "keywords cubiertas, verbos de acción, logros cuantificados."
        )
    )
    aprobado: bool = Field(
        description=f"True si la sección está lista (score >= {SCORE_APROBADO})."
    )
    feedback: str = Field(
        description=(
            "Si aprobado=False, qué falta exactamente: keywords ausentes, "
            "frases vagas, métricas sin cifra. Accionable para el redactor."
        )
    )


# ---------------------------------------------------------------------------
# 4. FACTORÍA DEL LLM (Azure / Anthropic / OpenAI)
# ---------------------------------------------------------------------------
def build_llm(temperature: float = 0.0):
    """Devuelve un chat model según las claves de entorno disponibles.

    Orden de preferencia:
      1. Azure AI Foundry / Azure OpenAI  (AZURE_OPENAI_ENDPOINT)
      2. Anthropic                         (ANTHROPIC_API_KEY)
      3. OpenAI público                    (OPENAI_API_KEY)
    """
    # 1. Azure AI Foundry (Azure OpenAI) -> proveedor por defecto del usuario.
    if os.getenv("AZURE_OPENAI_ENDPOINT"):
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            # Nombre del DEPLOYMENT en Azure (no el nombre del modelo base).
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            api_version=os.getenv("OPENAI_API_VERSION", "2024-10-21"),
            temperature=temperature,
        )

    # 2. Anthropic.
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model="claude-sonnet-4-6", temperature=temperature)

    # 3. OpenAI público.
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-4o", temperature=temperature)


# ---------------------------------------------------------------------------
# 5. BÚSQUEDA WEB (Tavily real o simulada)
# ---------------------------------------------------------------------------
def buscar_web(query: str) -> str:
    """Busca en la web información de la empresa (Tavily real o simulada).

    La invoca el nodo `investigar_empresa` del subgrafo `analisis_oferta` para
    enriquecer el perfil objetivo con contexto de la empresa (cultura, stack).

    Args:
        query: Términos de búsqueda en lenguaje natural.
    """
    # --- Búsqueda REAL con Tavily (si hay TAVILY_API_KEY en el entorno) ------
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        results = TavilySearch(max_results=3).invoke({"query": query})
        return str(results)

    # --- Búsqueda SIMULADA (sin clave API, para demo reproducible) ----------
    return (
        f"Resultado web simulado para: '{query}'. La empresa es una scale-up "
        "tecnológica con cultura data-driven: equipos pequeños y autónomos, "
        "despliegue continuo, decisiones basadas en métricas. Valoran la "
        "comunicación de resultados con impacto cuantificado, la mentalidad "
        "de producto y la experiencia práctica con IA generativa en producción. "
        "Proceso de selección con filtro ATS automático previo al screening "
        "humano. (Simulación: configura TAVILY_API_KEY para búsqueda real.)"
    )


# ---------------------------------------------------------------------------
# 6. PARSER DEL CV (markdown -> secciones)
# ---------------------------------------------------------------------------
_RE_SECCION = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def extraer_secciones(cv_markdown: str) -> tuple[str, list[dict]]:
    """Parte un CV en markdown en (cabecera, secciones).

    La cabecera es todo lo anterior a la primera `## ` (nombre, contacto...);
    se conserva tal cual y no entra en el map-reduce. Cada `## Título` abre una
    sección: {"nombre": título, "contenido": cuerpo hasta la siguiente `## `}.

    Returns:
        (cabecera, [{"nombre": str, "contenido": str}, ...]) en orden original.
    """
    matches = list(_RE_SECCION.finditer(cv_markdown))
    if not matches:
        # CV sin encabezados `## `: todo el texto es una única sección.
        return "", [{"nombre": "CV completo", "contenido": cv_markdown.strip()}]

    cabecera = cv_markdown[: matches[0].start()].strip()
    secciones: list[dict] = []
    for i, m in enumerate(matches):
        fin = matches[i + 1].start() if i + 1 < len(matches) else len(cv_markdown)
        secciones.append(
            {
                "nombre": m.group(1).strip(),
                "contenido": cv_markdown[m.end() : fin].strip(),
            }
        )
    return cabecera, secciones


# ---------------------------------------------------------------------------
# 7. CARGA DE DOCUMENTOS (markdown / txt / PDF)
# ---------------------------------------------------------------------------
def cargar_documento(path: Path) -> str:
    """Lee un fichero de CV u oferta y devuelve su TEXTO.

    - `.pdf`  -> extracción de texto con pypdf (página a página). El texto de
      un PDF pierde los encabezados markdown; el nodo `ingesta` del grafo lo
      detecta y reestructura con un LLM antes de seccionar.
    - resto   -> se lee como texto plano (markdown, txt...).
    """
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        paginas = [page.extract_text() or "" for page in reader.pages]
        texto = "\n\n".join(p.strip() for p in paginas if p.strip())
        if not texto.strip():
            raise ValueError(
                f"El PDF '{path.name}' no contiene texto extraíble "
                "(¿es un escaneo/imagen? Necesitaría OCR)."
            )
        return texto
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. EXPORTACIÓN DEL CV FINAL A PDF
# ---------------------------------------------------------------------------
# Fuentes DejaVu del sistema (Linux): Unicode completo (acentos, €, •...).
# Si no existen, se cae a Helvetica (latin-1; los acentos del español caben).
_DEJAVU = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_DEJAVU_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def exportar_pdf(cv_markdown: str, destino: Path) -> None:
    """Renderiza el CV final (markdown) a un PDF legible con fpdf2.

    Renderizador ligero a medida: el CV que produce el grafo usa un markdown
    acotado (encabezados `#`/`##`, viñetas `-`/`*` y negritas `**`), así que
    no hace falta un conversor HTML completo. Las negritas las resuelve el
    modo `markdown=True` de fpdf2.
    """
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()

    if _DEJAVU.is_file() and _DEJAVU_BOLD.is_file():
        fuente = "DejaVu"
        pdf.add_font(fuente, "", str(_DEJAVU))
        pdf.add_font(fuente, "B", str(_DEJAVU_BOLD))
        # Cursiva mapeada a la regular: el modo markdown de fpdf2 exige que el
        # estilo "I" exista si aparece un *texto*; no queremos que reviente.
        pdf.add_font(fuente, "I", str(_DEJAVU))
        pdf.add_font(fuente, "BI", str(_DEJAVU_BOLD))
        codificar = lambda s: s  # Unicode completo.
    else:
        fuente = "Helvetica"
        codificar = lambda s: s.encode("latin-1", "replace").decode("latin-1")

    ancho = pdf.w - pdf.l_margin - pdf.r_margin

    for linea in cv_markdown.splitlines():
        texto = linea.rstrip()
        if not texto.strip():
            pdf.ln(2)
            continue
        if texto.startswith("# "):  # Nombre del candidato.
            pdf.set_font(fuente, "B", 18)
            pdf.multi_cell(ancho, 9, codificar(texto[2:]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif texto.startswith("## "):  # Sección.
            pdf.ln(2)
            pdf.set_font(fuente, "B", 13)
            pdf.multi_cell(ancho, 7, codificar(texto[3:]), new_x="LMARGIN", new_y="NEXT")
            # Regla horizontal bajo el título de sección.
            pdf.set_draw_color(120, 120, 120)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + ancho, pdf.get_y())
            pdf.ln(2)
        elif texto.lstrip().startswith(("- ", "* ")):  # Viñeta.
            pdf.set_font(fuente, "", 10.5)
            contenido = texto.lstrip()[2:]
            pdf.multi_cell(
                ancho - 5, 5.5, codificar(f"• {contenido}"),
                new_x="LMARGIN", new_y="NEXT", markdown=True,
            )
        else:  # Párrafo normal (puede llevar **negritas**).
            pdf.set_font(fuente, "", 10.5)
            pdf.multi_cell(
                ancho, 5.5, codificar(texto),
                new_x="LMARGIN", new_y="NEXT", markdown=True,
            )

    destino.parent.mkdir(exist_ok=True)
    pdf.output(str(destino))


# ---------------------------------------------------------------------------
# 9. VERIFICACIÓN DE LANGSMITH AL ARRANQUE
# ---------------------------------------------------------------------------
def verificar_langsmith() -> tuple[str, str]:
    """Comprueba la configuración de LangSmith ANTES de ejecutar el grafo.

    Una clave inválida no rompe el flujo, pero el ingestor de trazas en
    background escupe un error 403 ("Failed to multipart ingest runs") por
    cada lote. Mejor detectarlo al arrancar: si la clave no autentica, se
    DESACTIVA el tracing para esta sesión (LangSmith lo consulta en runtime,
    no al importar) y se avisa una sola vez.

    Returns:
        (estado, mensaje) donde estado es "ok" | "off" | "invalida".
    """
    tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    api_key = os.getenv("LANGSMITH_API_KEY", "")
    if not tracing or not api_key:
        return "off", "Tracing de LangSmith desactivado (sin LANGSMITH_TRACING/API_KEY)."

    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    try:
        import requests

        r = requests.get(
            f"{endpoint}/api/v1/sessions",
            params={"limit": 1},
            headers={"x-api-key": api_key},
            timeout=5,
        )
        if r.status_code == 200:
            proyecto = os.getenv("LANGSMITH_PROJECT", "default")
            return "ok", f"LangSmith activo · proyecto '{proyecto}'."
        os.environ["LANGSMITH_TRACING"] = "false"
        return "invalida", (
            f"La clave de LangSmith no autentica (HTTP {r.status_code}). "
            "Tracing DESACTIVADO para esta sesión. Genera una clave nueva en "
            "smith.langchain.com -> Settings -> API Keys y actualiza "
            "LANGSMITH_API_KEY en .env."
        )
    except Exception as e:
        # Sin red u otro fallo: desactivar también (evita el spam de errores).
        os.environ["LANGSMITH_TRACING"] = "false"
        return "invalida", f"No se pudo verificar LangSmith ({e}). Tracing desactivado."
