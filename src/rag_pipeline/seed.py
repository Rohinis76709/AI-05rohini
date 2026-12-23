# seed.py: indexes the bundled sample documentation into the configured local FAISS store

import argparse
import json
from pathlib import Path

from rag_pipeline.chunking import ChunkStrategy
from rag_pipeline.config import Settings
from rag_pipeline.models import IngestionResult
from rag_pipeline.service import RAGService


# Ingest the bundled sample documents, optionally skipping the ones already indexed.
def index_samples(
    service: RAGService, strategy: ChunkStrategy = "recursive", skip_indexed: bool = False
) -> list[IngestionResult]:
    indexed = (
        {item.source for item in service.knowledge_base.list_documents()}
        if skip_indexed
        else set()
    )
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample_docs"
    return [
        service.knowledge_base.ingest(path.name, path.read_bytes(), strategy)
        for path in sorted(sample_dir.glob("*"))
        if path.is_file() and path.name not in indexed
    ]


# Seed or refresh the sample corpus with the selected chunking strategy.
def main() -> None:
    parser = argparse.ArgumentParser(description="Index the sample internal documentation.")
    parser.add_argument(
        "--strategy", choices=["fixed", "recursive", "semantic"], default="recursive"
    )
    arguments = parser.parse_args()
    results = index_samples(RAGService(Settings.from_env()), arguments.strategy)
    print(json.dumps([item.model_dump(mode="json") for item in results], indent=2))


# Run the seed command when this script is executed directly.
if __name__ == "__main__":
    main()
