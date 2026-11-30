# Archived checkpoint replays

Greedy evaluation episodes (0–4) replayed from every saved policy with its own
evaluation seed by `scripts/export_episode.py`, including the kNN memory reads of
DTQN-kNN. They reproduce the grid's evaluation outcomes. Compressed JSON, one file
per run; they are kept here and not published on the site.

View them locally:

```bash
python scripts/build_viewer_site.py --export episodes/checkpoint-replays/<file>.json.gz --output-dir site
python -m http.server --directory site
```
