"""Regenerate graph_layout.png from the agent's current LangGraph workflow.

    python -m pip install pygraphviz    # once
    python draw_graph.py

Draws locally; does not contact Ollama or Questrade.
"""

from pathlib import Path

from agents.single_agent import build_graph

OUTPUT = Path(__file__).resolve().parent / "graph_layout.png"


def main() -> None:
    try:
        build_graph().get_graph().draw_png(str(OUTPUT))
    except ImportError as error:
        raise SystemExit(f"Install the drawing package first: {error}") from None
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
