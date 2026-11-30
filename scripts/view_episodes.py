"""Browse recorded experiments, runs, phases and episodes in a local web viewer."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.episode_server import create_viewer_server  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"Results directory does not exist: {args.results_dir}")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    try:
        server = create_viewer_server(args.results_dir, args.port)
    except OSError as error:
        parser.error(str(error))
    print(f"Episode viewer: http://127.0.0.1:{args.port}", flush=True)
    print(f"Reading recordings from {args.results_dir.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
