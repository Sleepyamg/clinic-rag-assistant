"""Index every supported file in a folder.

    docker compose exec backend python -m app.seed /data/clinic
"""
import asyncio
import sys
from pathlib import Path

from . import db
from .config import settings
from .ingest import SUPPORTED_EXTENSIONS, ingest_document
from .ml_client import MLClient


async def main(folder: str) -> None:
    root = Path(folder)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        print(f"No supported files found in {root}")
        return

    pool = await db.open_pool()
    ml = MLClient(settings.ml_url)
    print("Waiting for the ml service (first start downloads the models)...")
    await ml.wait_ready()

    for path in files:
        try:
            r = await ingest_document(pool, ml, path.name, path.read_bytes())
            print(f"  {r['status']:<9} {path.name}  ({r['num_chunks']} chunks)")
        except Exception as e:  # keep going with the other files
            print(f"  ERROR     {path.name}: {e}")

    await ml.aclose()
    await db.close_pool()
    print("Done. Restart is not needed; new documents are searchable immediately.")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "/data/clinic"))
