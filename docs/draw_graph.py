"""Regenerate agent_graph.png from the agent's current LangGraph workflow.

    python -m pip install pygraphviz    # once
    python -m docs.draw_graph

Draws locally; does not contact Ollama or Questrade.
"""

from pathlib import Path

from assistant.graph import build_graph

OUTPUT = Path(__file__).resolve().parent / "agent_graph.png"


def main() -> None:
    try:
        build_graph().get_graph().draw_png(str(OUTPUT))
    except ImportError as error:
        raise SystemExit(f"Install the drawing package first: {error}") from None
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
