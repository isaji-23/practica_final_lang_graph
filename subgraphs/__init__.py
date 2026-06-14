r"""
Paquete de SUBGRAFOS del agente CV Booster.

Expone los dos subgrafos compilados que el grafo padre (`graph.py`) añade como
nodos:

  - `analisis_oferta_subgraph` : fan-out ESTÁTICO (2 analistas en paralelo)
                                 que destila la oferta en `perfil_objetivo`.
                                 Reusa `CVState` del padre.
  - `mejorar_seccion_subgraph` : WORKER del map-reduce (lo instancia `Send`,
                                 una copia por sección). Esquema PROPIO
                                 (`SeccionState`) con `output_schema` reducido
                                 y bucle interno redactor <-> crítico ATS.

Ambos se compilan SIN checkpointer: el `MemorySaver` del padre se propaga,
requisito para que los `interrupt()` del padre pausen y reanuden el conjunto.
"""

from subgraphs.analisis_oferta import analisis_oferta_subgraph
from subgraphs.mejorar_seccion import mejorar_seccion_subgraph

__all__ = ["analisis_oferta_subgraph", "mejorar_seccion_subgraph"]
