"""
spaCy-based Named Entity Recognition for FLUXGRAPHRAG.

Replaces the LLM-based NER from HippoRAG's OpenIE pipeline.
Uses en_core_web_trf (transformer model) for high-quality entity extraction
with type labels (PERSON, ORG, GPE, etc.).
"""

import spacy
from typing import List, Dict, Any, Tuple

from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

# Entity types not useful for relation extraction
DEFAULT_EXCLUDED_LABELS = {"CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY", "TIME"}


class SpacyNER:
    """spaCy-based entity extractor with token-level chunking."""

    def __init__(
        self,
        model_name: str = "en_core_web_trf",
        chunk_size: int = 512,
        excluded_labels: set = None,
        max_entities_per_chunk: int = 50,
    ):
        self.chunk_size = chunk_size
        self.excluded_labels = excluded_labels or DEFAULT_EXCLUDED_LABELS
        self.max_entities_per_chunk = max_entities_per_chunk

        logger.info(f"Loading spaCy model: {model_name}")
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.error(f"Model {model_name} not found. Run: python -m spacy download {model_name}")
            raise
        logger.info(f"spaCy model loaded, chunk_size={chunk_size}")

    def chunk_text_by_tokens(self, text: str) -> List[Dict[str, Any]]:
        """Split text into chunks of fixed token length."""
        doc = self.nlp(text)
        chunks = []
        current_tokens = []
        for i, token in enumerate(doc):
            current_tokens.append(token)
            if len(current_tokens) >= self.chunk_size or i == len(doc) - 1:
                if current_tokens:
                    start = current_tokens[0].idx
                    end = current_tokens[-1].idx + len(current_tokens[-1].text)
                    chunks.append({
                        "chunk_id": len(chunks),
                        "text": text[start:end],
                        "start_char": start,
                        "end_char": end,
                        "num_tokens": len(current_tokens),
                    })
                    current_tokens = []
        return chunks

    def extract_entities_from_chunk(self, chunk_text: str) -> List[Dict[str, Any]]:
        """Extract named entities from a text chunk."""
        doc = self.nlp(chunk_text)
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "label_description": spacy.explain(ent.label_),
            })
        return entities

    def filter_entities(self, entities: List[Dict]) -> List[Dict]:
        """Remove low-value entity types and deduplicate."""
        filtered = [e for e in entities if e.get("label") not in self.excluded_labels]
        seen = set()
        unique = []
        for e in filtered:
            key = (e["text"], e["label"])
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return unique[:self.max_entities_per_chunk]

    def extract(self, text: str) -> List[Dict[str, Any]]:
        """Full pipeline: chunk text → extract entities → filter.

        Returns list of dicts with keys: chunk_id, chunk_text, entities, num_tokens.
        """
        chunks = self.chunk_text_by_tokens(text)
        results = []
        for chunk in chunks:
            raw_entities = self.extract_entities_from_chunk(chunk["text"])
            filtered = self.filter_entities(raw_entities)
            results.append({
                "chunk_id": chunk["chunk_id"],
                "chunk_text": chunk["text"],
                "num_tokens": chunk["num_tokens"],
                "entities": filtered,
                "num_entities": len(filtered),
            })
        logger.info(f"spaCy NER: {len(chunks)} chunks, "
                     f"{sum(r['num_entities'] for r in results)} entities")
        return results
