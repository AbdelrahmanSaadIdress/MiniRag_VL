import asyncio
import logging
from typing import List

logger = logging.getLogger("uvicorn")


async def index_chunks_into_graph(graph_client, extractor, project_id: str,
                                chunks: list, workers: int = 4) -> int:
    """Extract entities/relations for `chunks` and store them in the graph.
    Extraction runs in parallel threads; writes are sequential, because
    concurrent MERGEs on the same entity can deadlock in Neo4j.
    A graph failure never breaks vector indexing: it is logged and skipped.
    Returns the number of chunks that produced at least one entity."""
    if not chunks:
        return 0

    texts = [c.chunk_text for c in chunks]
    try:
        extracted: List[dict] = await asyncio.to_thread(extractor.extract_many, texts, workers)
    except Exception:
        logger.exception("Graph extraction failed for a batch")
        return 0

    stored = 0
    for chunk, graph in zip(chunks, extracted):
        if not graph["entities"]:
            continue
        try:
            await graph_client.upsert_graph(
                project_id=project_id,
                chunk_id=chunk.id,
                asset_id=chunk.chunk_asset_id,
                entities=graph["entities"],
                relations=graph["relations"],
            )
            stored += 1
        except Exception:
            logger.exception("Graph upsert failed for chunk %s", chunk.id)
    return stored