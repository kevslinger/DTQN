"""Build a static copy of the episode viewer from exports, e.g. for GitHub Pages.

The page needs no server: it reads exports.json and the export files next to it.
Usage: python scripts/build_viewer_site.py --export results/episode-visualizations/X.json
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.episode_library import read_export  # noqa: E402
from utils.episode_viewer import VIEWER_ROOT, write_viewer  # noqa: E402

DEFAULT_EXPORTS = Path("results/episode-visualizations")
ASSETS = ("index.html", "viewer.js", "viewer.css")


def labelled(data: Dict[str, Any]) -> Dict[str, Any]:
    """Group published exports by task and name runs by model and seed."""
    parameters = data.get("parameters", {})
    task = parameters.get("env", "Episodes")
    if "corridor_length" in parameters and "TMaze" in task:
        task += f" · corridor {parameters['corridor_length']}"
    data["experiment"] = f"{task} · context {parameters.get('context', '?')}"
    data["run"] = (
        f"{parameters.get('model', 'model')} · seed {parameters.get('training_seed', '?')}"
    )
    # Local paths mean nothing on the published page
    data.pop("model_path", None)
    data.pop("source_path", None)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        type=Path,
        action="append",
        help=f"Export to publish (default: every .json in {DEFAULT_EXPORTS})",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("site"))
    args = parser.parse_args()
    exports = args.export or sorted(DEFAULT_EXPORTS.glob("*.json"))
    if not exports:
        parser.error("No exports found; create them with scripts/export_episode.py")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    data_dir = args.output_dir / "exports"
    data_dir.mkdir(parents=True)
    for asset in ASSETS:
        shutil.copy(VIEWER_ROOT / asset, args.output_dir / asset)
    # Versioned asset URLs, so returning visitors never mix old and new files
    page = args.output_dir / "index.html"
    html = page.read_text(encoding="utf-8")
    for asset in ("viewer.js", "viewer.css"):
        digest = hashlib.sha256((VIEWER_ROOT / asset).read_bytes()).hexdigest()[:10]
        html = html.replace(f'"{asset}"', f'"{asset}?v={digest}"')
    page.write_text(html, encoding="utf-8")
    # GitHub Pages would otherwise run Jekyll over the files
    (args.output_dir / ".nojekyll").touch()
    listed = []
    for path in exports:
        write_viewer(data_dir / f"{path.stem}.json", labelled(read_export(path)))
        listed.append(f"exports/{path.stem}.json")
    (args.output_dir / "exports.json").write_text(json.dumps(listed, indent=1) + "\n")
    print(f"Wrote {args.output_dir} with {len(listed)} export(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
