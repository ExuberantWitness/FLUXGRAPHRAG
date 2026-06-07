"""
Schema-aware relation extraction for FLUXGRAPHRAG.

Uses spaCy-extracted entities (with type labels) as input,
calls LLM to extract relations between entities.
Only this step requires an LLM API call (e.g., DeepSeek).
"""

import json
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor

from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


# ── Prompt templates ────────────────────────────────────────────────────

RELATION_EXTRACTION_SYSTEM_PROMPT = """You are an expert in knowledge graph construction and relation extraction.
Your task is to extract relations between given entities from the provided text.

## Instructions:
1. Analyze the text carefully and identify meaningful relations between the provided entities.
2. Only extract relations that are explicitly stated or strongly implied in the text.
3. Use lowercase and underscores for relation names (e.g., "works_for", "located_in").
4. Ensure relations are directional: (subject_entity, relation, object_entity).
5. Do not invent relations that are not supported by the text.

## Output Format:
Return a JSON array of relation triples. Each triple should have:
- "head": the subject entity (exactly as provided)
- "relation": the relation type
- "tail": the object entity (exactly as provided)
- "head_type": the entity type/label of the head entity (exactly as provided)
- "tail_type": the entity type/label of the tail entity (exactly as provided)

Example output:
```json
[
  {
    "head": "Apple Inc.",
    "relation": "founded_in",
    "tail": "1976",
    "head_type": "ORG",
    "tail_type": "DATE"
  }
]
```

If no valid relations can be extracted, return an empty array: []"""

RELATION_EXTRACTION_USER_TEMPLATE = """## Text:
{text}

## Entities to consider:
{entities}

Please extract all meaningful relations between these entities based on the text above.
Return your answer as a JSON array following the specified format."""


# ── Data classes ────────────────────────────────────────────────────────

@dataclass
class RelationTriple:
    head: str
    relation: str
    tail: str
    head_type: str
    tail_type: str
    chunk_id: str

    def to_dict(self):
        return asdict(self)

    @property
    def triple(self) -> tuple:
        return (self.head, self.relation, self.tail)

    @property
    def schema(self) -> tuple:
        return (self.head_type, self.relation, self.tail_type)


@dataclass
class TripleWithSchema:
    triple: Tuple[str, str, str]
    schema: Tuple[str, str, str]
    chunk_id: str
    passage: str


# ── Helpers ─────────────────────────────────────────────────────────────

EXCLUDED_LABELS = {"CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY"}


def format_entities_for_prompt(entities: List[Dict]) -> str:
    """Format entity list as '- text (LABEL)' lines."""
    unique = {}
    for e in entities:
        text, label = e.get("text", ""), e.get("label", "UNKNOWN")
        if text not in unique:
            unique[text] = label
    return "\n".join(f"- {t} ({l})" for t, l in unique.items())


def filter_entities(entities: List[Dict], max_count: int = 50) -> List[Dict]:
    """Remove excluded types and deduplicate."""
    filtered = [e for e in entities if e.get("label") not in EXCLUDED_LABELS]
    seen = set()
    unique = []
    for e in filtered:
        key = (e["text"], e["label"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique[:max_count]


def _validate_relation(item: dict) -> bool:
    required = ["head", "relation", "tail", "head_type", "tail_type"]
    return all(f in item and item[f] for f in required)


def _parse_json_response(text: str) -> Optional[list]:
    """Extract JSON array from LLM response, handling markdown code blocks."""
    # Try direct parse
    text = text.strip()
    if text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    # Try extracting from markdown code block
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    # Try finding array in text
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ── Extractor class ─────────────────────────────────────────────────────

class RelationExtractor:
    """Schema-aware relation extractor using LLM."""

    def __init__(self, llm_model, max_entities_per_chunk: int = 50):
        """
        Args:
            llm_model: HippoRAG's LLM instance (BaseLLM, e.g., CacheOpenAI)
            max_entities_per_chunk: cap on entities sent to LLM per chunk
        """
        self.llm_model = llm_model
        self.max_entities_per_chunk = max_entities_per_chunk
        logger.info("RelationExtractor initialized")

    def _build_messages(self, chunk_text: str, entities: List[Dict]) -> List[Dict[str, str]]:
        entities_str = format_entities_for_prompt(entities)
        user_content = RELATION_EXTRACTION_USER_TEMPLATE.format(
            text=chunk_text, entities=entities_str
        )
        return [
            {"role": "system", "content": RELATION_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def extract_relations_from_chunk(
        self, chunk_text: str, entities: List[Dict], chunk_id: str
    ) -> List[RelationTriple]:
        """Extract relations from a single chunk via LLM."""
        filtered = filter_entities(entities, self.max_entities_per_chunk)
        if len(filtered) < 2:
            return []

        messages = self._build_messages(chunk_text, filtered)
        try:
            response_text, metadata = self.llm_model.infer(messages)
            parsed = _parse_json_response(response_text)
            if not parsed:
                return []

            triples = []
            for item in parsed:
                if _validate_relation(item):
                    triples.append(RelationTriple(
                        head=item["head"], relation=item["relation"], tail=item["tail"],
                        head_type=item["head_type"], tail_type=item["tail_type"],
                        chunk_id=str(chunk_id),
                    ))
            return triples
        except Exception as e:
            logger.warning(f"Chunk {chunk_id} relation extraction failed: {e}")
            return []

    def extract_relations_batch(
        self, chunks_with_entities: List[Dict], max_workers: int = 4
    ) -> List[RelationTriple]:
        """Parallel batch extraction via ThreadPoolExecutor."""
        def _process(chunk_data):
            return self.extract_relations_from_chunk(
                chunk_data["chunk_text"],
                chunk_data.get("entities", []),
                str(chunk_data["chunk_id"]),
            )

        all_triples = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_process, c): c for c in chunks_with_entities}
            for i, future in enumerate(futures):
                result = future.result()
                all_triples.extend(result)
                if (i + 1) % 50 == 0:
                    logger.info(f"Relation extraction: {i+1}/{len(chunks_with_entities)} chunks done")

        logger.info(f"Relation extraction complete: {len(all_triples)} relations from {len(chunks_with_entities)} chunks")
        return all_triples

    def extract_from_chunk_streaming(
        self, chunk_text: str, entities: List[Dict], chunk_id: str
    ) -> List[TripleWithSchema]:
        """Extract relations returning TripleWithSchema objects."""
        triples = self.extract_relations_from_chunk(chunk_text, entities, chunk_id)
        return [
            TripleWithSchema(triple=t.triple, schema=t.schema, chunk_id=str(chunk_id), passage=chunk_text)
            for t in triples
        ]
