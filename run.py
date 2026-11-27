"""Launch the Cortex local knowledge workspace server."""

import argparse
import uvicorn


def main():
    parser = argparse.ArgumentParser(
        description="Run the Cortex local knowledge workspace server."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    uvicorn.run(
        "src.knowledge_graph.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
