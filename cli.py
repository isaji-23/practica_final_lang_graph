r"""
CLI interactiva (Rich) del CV Booster.

Punto de entrada del proyecto. Pide un CV y una oferta (con ejemplos en
`data/` por defecto), ejecuta el grafo (definido en `graph.py`) renderizando
cada nodo a medida que se emite y gestiona los DOS puntos de human-in-the-loop:

  1. Revisión del plan de mejoras (editar/descartar antes del map-reduce).
  2. Revisión del CV final (aprobar o rehacer secciones concretas).

Al terminar guarda el CV mejorado en `output/cv_mejorado.md`.

Ejecutar:  python cli.py
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command

# Rich: interfaz visual avanzada en terminal (banner, spinner, Markdown).
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from graph import app
from tools import (
    MAX_RONDAS_REHACER,
    CVState,
    cargar_documento,
    exportar_pdf,
    verificar_langsmith,
)

console = Console()

BASE_DIR = Path(__file__).parent
CV_DEFECTO = BASE_DIR / "data" / "cv_ejemplo.md"
OFERTA_DEFECTO = BASE_DIR / "data" / "oferta_ejemplo.md"
SALIDA_MD = BASE_DIR / "output" / "cv_mejorado.md"
SALIDA_PDF = BASE_DIR / "output" / "cv_mejorado.pdf"

# Dónde busca el selector de ficheros (además de rutas tecleadas/arrastradas).
DIRS_BUSQUEDA = [
    BASE_DIR / "data",
    Path.cwd(),
    Path.home() / "Descargas",
    Path.home() / "Downloads",
    Path.home() / "Documentos",
    Path.home() / "Documents",
    Path.home() / "Escritorio",
    Path.home() / "Desktop",
]
EXTENSIONES = {".md", ".pdf", ".txt"}
MAX_CANDIDATOS = 8
# Ficheros de proyecto que nunca son un CV/oferta: fuera del menú.
NOMBRES_EXCLUIDOS = {"readme.md", "requirements.txt", "claude.md", "license.txt"}


# ---------------------------------------------------------------------------
# 1. RENDER DE NODOS
# ---------------------------------------------------------------------------
# Etiqueta visual (emoji + color + título) para cada nodo del grafo.
NODE_STYLE = {
    "ingesta": ("📄", "blue", "Ingesta (parsea el CV en secciones)"),
    "extraer_requisitos": ("🧾", "magenta", "Analista de requisitos (oferta)"),
    "investigar_empresa": ("🏢", "magenta", "Investigador de empresa (web)"),
    "consolidar": ("🧩", "blue", "Consolidación del perfil objetivo"),
    "diagnostico": ("🩺", "cyan", "Diagnóstico (CV vs oferta)"),
    "revisar_plan": ("🙋", "green", "Plan revisado por el humano"),
    "redactor": ("✍️", "magenta", "Redactor (reescribe una sección · MAP)"),
    "critico_ats": ("🔎", "yellow", "Crítico ATS (evalúa la sección)"),
    "ensamblar": ("🧵", "cyan", "Ensamblador (REDUCE: recompone el CV)"),
    "revision_final": ("🙋", "green", "Revisión final del humano"),
    "registrar_feedback": ("📡", "blue", "Feedback registrado en LangSmith"),
}

# Subgrafos añadidos como nodo en el padre. Con `subgraphs=True` cada subgrafo
# emite DOS veces: sus nodos internos (con namespace) y un parche AGREGADO a
# nivel padre. Pintamos solo los internos y saltamos el agregado.
SUBGRAPH_NODES = {"analisis_oferta", "mejorar_seccion"}


def _render_node(nodo: str, salida: dict) -> None:
    """Pinta la salida de UN nodo del grafo con formato Rich."""
    emoji, color, titulo = NODE_STYLE.get(nodo, ("•", "white", nodo))
    console.print(f"\n[bold {color}]{emoji} {titulo}[/bold {color}]")

    # Ingesta: secciones detectadas en el CV.
    if nodo == "ingesta" and salida.get("secciones"):
        nombres = " · ".join(s["nombre"] for s in salida["secciones"])
        console.print(f"  [dim]Secciones detectadas:[/dim] {nombres}")

    # Analista de requisitos: keywords ATS extraídas de la oferta.
    if salida.get("requisitos"):
        r = salida["requisitos"]
        console.print(f"  [bold]{r.get('puesto', '')}[/bold] · {r.get('seniority', '')}")
        console.print(f"  [dim]Keywords ATS:[/dim] {', '.join(r.get('keywords_ats', []))}")

    # Investigador de empresa: bullets de contexto.
    if salida.get("info_empresa"):
        console.print(Panel(salida["info_empresa"], border_style="magenta", expand=False))

    # Diagnóstico: score inicial + gaps (el plan se pinta en el panel HITL-1).
    if nodo == "diagnostico":
        console.print(f"  Score ATS inicial: [bold red]{salida.get('score_inicial', '?')}/100[/bold red]")
        for gap in salida.get("gaps", []):
            console.print(f"  [yellow]⚠ Gap real:[/yellow] {gap}")

    # Redactor (worker del MAP): preview del borrador de SU sección.
    if salida.get("borrador"):
        txt = salida["borrador"]
        preview = txt if len(txt) <= 300 else txt[:300] + " […]"
        console.print(Panel(preview, title=f"borrador · intento {salida.get('intentos', '?')}", border_style="magenta", expand=False))

    # Crítico ATS: sección cerrada (con score) o feedback de reintento.
    if nodo == "critico_ats":
        for s in salida.get("secciones_mejoradas") or []:
            check = "✓" if s["aprobada_por_critico"] else "✗ (intentos agotados)"
            console.print(
                f"  [bold green]{check}[/bold green] «{s['nombre']}» "
                f"→ score [bold]{s['score']}/100[/bold] en {s['intentos']} intento(s)"
            )
        if salida.get("feedback_ats"):
            console.print(Panel(salida["feedback_ats"], title="↩ Reintento de sección", border_style="red", expand=False))

    # Ensamblador: scores antes/después (el CV se pinta en el panel HITL-2).
    if nodo == "ensamblar":
        console.print(f"  Score ATS final estimado: [bold green]{salida.get('score_final', '?')}/100[/bold green]")

    # Revisión final: resultado de la decisión humana.
    if nodo == "revision_final":
        if salida.get("aprobado"):
            console.print("  [bold green]✓ CV APROBADO por el humano[/bold green]")
        elif salida.get("secciones_a_rehacer"):
            nombres = ", ".join(s["nombre"] for s in salida["secciones_a_rehacer"])
            console.print(f"  [yellow]↩ Re-map selectivo:[/yellow] {nombres}")


# ---------------------------------------------------------------------------
# 2. GESTIÓN DE LOS DOS PUNTOS HITL
# ---------------------------------------------------------------------------
def _hitl_revision_plan(payload: dict) -> dict:
    """HITL-1: muestra el plan de mejoras y recoge la edición del humano.

    Devuelve el dict que `revisar_plan` espera vía `Command(resume=...)`.
    """
    tabla = Table(title=f"Plan de mejoras · score ATS actual: {payload['score_inicial']}/100")
    tabla.add_column("nº", style="bold cyan", justify="right")
    tabla.add_column("Sección", style="bold")
    tabla.add_column("Acciones propuestas")
    for i, m in enumerate(payload["plan"], 1):
        tabla.add_row(str(i), m["seccion"], "\n".join(f"• {a}" for a in m["acciones"]))
    console.print()
    console.print(tabla)
    if payload.get("gaps"):
        console.print("[yellow]Gaps reales (el CV no los puede maquillar):[/yellow] " + " · ".join(payload["gaps"]))

    console.print(
        Panel(
            Text.from_markup(
                "[bold]" + payload["mensaje"] + "[/bold]\n\n"
                "[dim][Enter] / 'ok'  → aprobar el plan tal cual\n"
                "'quitar 2,4'      → descartar las mejoras nº 2 y 4\n"
                "texto libre       → añadir una indicación global al plan[/dim]"
            ),
            title="🙋 Human-in-the-loop · 1/2 · plan de mejoras",
            border_style="green",
            expand=False,
        )
    )
    resp = console.input("[bold green]❯ Tu decisión:[/bold green] ").strip()

    if resp.lower() in ("", "ok", "aprobar", "si", "sí"):
        return {"accion": "ok"}
    if resp.lower().startswith("quitar"):
        numeros = [int(n) for n in resp[6:].replace(",", " ").split() if n.isdigit()]
        return {"accion": "editar", "quitar": numeros}
    return {"accion": "editar", "extra": resp}


def _hitl_revision_final(payload: dict) -> dict:
    """HITL-2: muestra el CV final y recoge el veredicto del humano.

    Devuelve el dict que `revision_final` espera vía `Command(resume=...)`.
    """
    console.print()
    console.print(Panel(Markdown(payload["cv_final"]), title="📝 CV mejorado", border_style="cyan"))

    tabla = Table(title=f"Score ATS: {payload['score_inicial']} → {payload['score_final']} / 100")
    tabla.add_column("Sección", style="bold")
    tabla.add_column("Score", justify="right")
    tabla.add_column("Cambios aplicados")
    for s in payload["secciones_mejoradas"]:
        tabla.add_row(s["nombre"], f"{s['score']}/100", "\n".join(f"• {c}" for c in s["cambios"]))
    console.print(tabla)

    rondas_restantes = MAX_RONDAS_REHACER - payload["ronda"]
    console.print(
        Panel(
            Text.from_markup(
                "[bold]" + payload["mensaje"] + "[/bold]\n\n"
                "[dim][Enter] / 'ok'                       → aprobar el CV\n"
                "'rehacer Experiencia: añade métricas'   → rehacer SOLO esa sección con tu guía\n"
                "  (varias separadas por ';' — rondas restantes: "
                f"{rondas_restantes})[/dim]"
            ),
            title="🙋 Human-in-the-loop · 2/2 · CV final",
            border_style="green",
            expand=False,
        )
    )
    resp = console.input("[bold green]❯ Tu decisión:[/bold green] ").strip()

    if not resp.lower().startswith("rehacer"):
        return {"accion": "aprobar"}

    # "rehacer A: guía; B: guía" -> [{"nombre": "A", "guia": "..."}, ...]
    secciones = []
    for trozo in resp[7:].split(";"):
        trozo = trozo.strip()
        if not trozo:
            continue
        nombre, _, guia = trozo.partition(":")
        secciones.append({"nombre": nombre.strip(), "guia": guia.strip()})
    if not secciones:
        return {"accion": "aprobar"}
    return {"accion": "rehacer", "secciones": secciones}


# ---------------------------------------------------------------------------
# 3. EJECUCIÓN DEL GRAFO
# ---------------------------------------------------------------------------
def run_booster(cv_texto: str, oferta_texto: str) -> None:
    """Ejecuta el grafo renderizando cada nodo EN CUANTO se emite.

    El grafo se PAUSA dos veces (`interrupt()` en `revisar_plan` y
    `revision_final`); en cada pausa se pide la decisión al humano y se
    reanuda con `Command(resume=...)`, hasta terminar sin interrupciones.
    """
    estado_inicial: CVState = {
        "cv_original": cv_texto,
        "oferta": oferta_texto,
        "secciones_mejoradas": [],
    }

    # `thread_id` único por ejecución: el checkpointer indexa el estado por él
    # (imprescindible para pausar/reanudar). Los `tags`/`metadata` de este
    # config viajan al TRACE RAÍZ de LangSmith: permiten filtrar ejecuciones
    # del proyecto en el dashboard y correlacionarlas con el feedback humano.
    config = {
        "configurable": {"thread_id": uuid4().hex},
        "recursion_limit": 80,
        "tags": ["cv-booster"],
        "metadata": {"app": "cv-booster", "version": "1.0"},
    }

    # Primera entrada = estado inicial; tras una pausa = Command(resume=...).
    entrada: object = estado_inicial
    while True:
        interrupcion = None
        with console.status("[cyan]Procesando…[/cyan]", spinner="dots") as status:
            # `subgraphs=True`: emite también los nodos INTERNOS de los
            # subgrafos como tuplas (namespace, parche). Sin la bandera solo
            # veríamos los dos nodos-subgrafo del padre.
            for _namespace, paso in app.stream(entrada, config, subgraphs=True):
                for nodo, salida in paso.items():
                    if nodo == "__interrupt__":
                        interrupcion = salida
                        continue
                    # Parche AGREGADO de un subgrafo a nivel padre: sus nodos
                    # internos ya se pintaron -> se salta para no duplicar.
                    if _namespace == () and nodo in SUBGRAPH_NODES:
                        continue
                    if salida is None:
                        continue
                    status.stop()
                    _render_node(nodo, salida)
                    status.update("[cyan]Procesando siguiente paso…[/cyan]")
                    status.start()

        # Sin interrupción pendiente: el grafo terminó.
        if interrupcion is None:
            break
        # Hay pausa: el payload dice QUÉ punto HITL es (tipo).
        payload = interrupcion[0].value if interrupcion else {}
        if payload.get("tipo") == "revision_plan":
            decision = _hitl_revision_plan(payload)
        else:
            decision = _hitl_revision_final(payload)
        entrada = Command(resume=decision)

    # Persistimos el resultado final desde el estado del checkpointer,
    # en ambos formatos: markdown (editable) y PDF (listo para enviar).
    estado = app.get_state(config).values
    if estado.get("cv_final"):
        SALIDA_MD.parent.mkdir(exist_ok=True)
        SALIDA_MD.write_text(estado["cv_final"], encoding="utf-8")
        console.print(f"\n[bold green]💾 CV mejorado guardado en:[/bold green] {SALIDA_MD}")
        try:
            exportar_pdf(estado["cv_final"], SALIDA_PDF)
            console.print(f"[bold green]💾 Versión PDF guardada en:[/bold green]  {SALIDA_PDF}")
        except Exception as e:
            # El PDF es un extra: si falla, el markdown ya está a salvo.
            console.print(f"[yellow]No se pudo generar el PDF: {e}[/yellow]")


# ---------------------------------------------------------------------------
# 4. BANNER Y BUCLE REPL
# ---------------------------------------------------------------------------
def _banner() -> None:
    console.print(
        Panel.fit(
            Text.from_markup(
                "[bold cyan]CV Booster[/bold cyan] · optimiza tu CV contra una oferta\n"
                "[white]LangGraph: subgrafos + map-reduce (Send) + HITL×2 · "
                "LangSmith: trazas + feedback[/white]\n"
                "[dim]Acepta CV en md, pdf o txt · [Enter] usa los ejemplos "
                "de data/ · 'exit' para salir[/dim]"
            ),
            border_style="cyan",
            title="🚀 LangGraph UI",
        )
    )


def _candidatos() -> list[Path]:
    """Ficheros candidatos (md/pdf/txt) de los directorios habituales.

    Ordenados por fecha de modificación descendente: el CV que acabas de
    exportar/descargar aparece el primero. Limitado a MAX_CANDIDATOS.
    """
    vistos: dict[Path, Path] = {}
    for d in DIRS_BUSQUEDA:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if (
                f.is_file()
                and f.suffix.lower() in EXTENSIONES
                and f.name.lower() not in NOMBRES_EXCLUIDOS
            ):
                vistos[f.resolve()] = f.resolve()
    return sorted(vistos.values(), key=lambda f: f.stat().st_mtime, reverse=True)[
        :MAX_CANDIDATOS
    ]


def _normalizar_ruta(entrada: str) -> Path:
    """Limpia una ruta tecleada o ARRASTRADA al terminal.

    El drag&drop suele envolver la ruta en comillas y escapar espacios
    (`/home/u/Mi\\ CV.pdf`); aquí se deshace todo eso y se expande `~`.
    """
    ruta = entrada.strip().strip("'\"").replace("\\ ", " ")
    return Path(ruta).expanduser()


def _elegir_fichero(titulo: str, defecto: Path) -> str | None:
    """Selector de fichero: menú numerado + ruta libre + drag&drop.

    Muestra los candidatos recientes de los directorios habituales; el usuario
    elige por número, teclea/arrastra una ruta, o pulsa Enter para el ejemplo.
    Devuelve el TEXTO del documento (los PDF se extraen con pypdf) o None si
    el usuario quiere salir.
    """
    candidatos = _candidatos()

    tabla = Table(title=f"📂 {titulo}", title_justify="left")
    tabla.add_column("nº", style="bold cyan", justify="right")
    tabla.add_column("Fichero", style="bold")
    tabla.add_column("Carpeta", style="dim")
    tabla.add_column("Tipo", justify="center")
    for i, f in enumerate(candidatos, 1):
        tipo = f.suffix.lstrip(".").upper()
        tabla.add_row(str(i), f.name, str(f.parent).replace(str(Path.home()), "~"), tipo)
    console.print()
    console.print(tabla)
    console.print(
        f"[dim][Enter] = ejemplo ({defecto.name}) · nº de la lista · "
        "ruta (puedes ARRASTRAR el fichero aquí) · 'exit' para salir[/dim]"
    )

    while True:
        entrada = console.input("[bold green]❯ Fichero:[/bold green] ").strip()
        if entrada.lower() in ("exit", "quit", "salir"):
            return None

        if not entrada:
            path = defecto
        elif entrada.isdigit() and 1 <= int(entrada) <= len(candidatos):
            path = candidatos[int(entrada) - 1]
        else:
            path = _normalizar_ruta(entrada)

        if not path.is_file():
            console.print(f"[red]No existe el fichero: {path}[/red]")
            continue
        if path.suffix.lower() not in EXTENSIONES:
            console.print(f"[red]Formato no soportado ({path.suffix}). Usa md, pdf o txt.[/red]")
            continue
        try:
            texto = cargar_documento(path)
        except Exception as e:
            console.print(f"[red]{e}[/red]")
            continue
        console.print(f"[dim]  → {path} ({len(texto)} caracteres)[/dim]")
        if path.suffix.lower() == ".pdf":
            console.print(
                "[dim]  PDF detectado: el nodo de ingesta lo reestructurará a "
                "markdown con un LLM antes de seccionar.[/dim]"
            )
        return texto


def main() -> None:
    """REPL: lee CV + oferta, ejecuta el grafo, repite hasta 'exit'."""
    # Windows: fuerza UTF-8 para no romper spinner Braille / emojis.
    if os.name == "nt":
        import sys

        sys.stdout.reconfigure(encoding="utf-8")

    _banner()

    # Verificación temprana de LangSmith: una clave inválida no rompe el grafo,
    # pero su ingestor de trazas escupiría un error 403 por cada lote. Si no
    # autentica, se desactiva el tracing para la sesión y se avisa UNA vez.
    estado_ls, msg_ls = verificar_langsmith()
    estilo = {"ok": "green", "off": "dim", "invalida": "bold yellow"}[estado_ls]
    console.print(f"[{estilo}]◈ {msg_ls}[/{estilo}]")

    while True:
        try:
            cv = _elegir_fichero("Tu CV (md, pdf o txt)", CV_DEFECTO)
            if cv is None:
                break
            oferta = _elegir_fichero("Oferta de empleo (md, pdf o txt)", OFERTA_DEFECTO)
            if oferta is None:
                break

            run_booster(cv, oferta)
            console.print("\n[dim]" + "─" * 60 + "[/dim]")
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupción detectada. Saliendo…[/yellow]")
            break
        except Exception as e:
            # Un fallo de una ejecución NO debe tumbar el REPL.
            console.print(f"\n[bold red][Error de ejecución]: {e}[/bold red]")

    console.print("[yellow]Cerrando sesión. ¡Suerte con la candidatura![/yellow]")


if __name__ == "__main__":
    main()
