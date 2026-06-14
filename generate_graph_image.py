r"""
Genera la imagen del grafo LangGraph en `img/`.

Usa el grafo compilado (`app`) y su representación interna para dibujar el
diagrama de nodos y bordes (con los subgrafos expandidos via `xray=1`).
Dos formatos:

  - PNG vía Mermaid (`draw_mermaid_png`): requiere conexión a internet, pues
    renderiza a través del servicio mermaid.ink.
  - Mermaid en texto (`draw_mermaid`): siempre disponible, se guarda como
    `.mmd` por si se quiere renderizar en otra herramienta sin red.

Ejecutar:  python generate_graph_image.py
"""

from __future__ import annotations

from pathlib import Path

from graph import app

# Carpeta de salida (se crea si no existe).
OUT_DIR = Path(__file__).parent / "img"
OUT_DIR.mkdir(exist_ok=True)

# Representación del grafo compilado. `xray=1` expande un nivel de subgrafos:
# se ven los nodos internos de `analisis_oferta` y `mejorar_seccion`.
grafo = app.get_graph(xray=1)

# 1) Mermaid en texto: respaldo sin red.
mmd_path = OUT_DIR / "grafo_flujo.mmd"
mmd_path.write_text(grafo.draw_mermaid(), encoding="utf-8")
print(f"Mermaid (texto) -> {mmd_path}")

# 2) PNG vía mermaid.ink (necesita internet).
png_path = OUT_DIR / "grafo_flujo.png"
try:
    png_path.write_bytes(grafo.draw_mermaid_png())
    print(f"PNG             -> {png_path}")
except Exception as e:
    print(f"[aviso] No se pudo generar el PNG (¿sin internet?): {e}")
    print("        El .mmd sí se generó; renderízalo en https://mermaid.live")
