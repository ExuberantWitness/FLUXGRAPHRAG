"""
Three-layer memory structure for FLUXGRAPHRAG.

Schema layer (type-level ontologies)
  ↔ Fact layer (entity-level triples)
  ↔ Passage layer (text chunks)

Bidirectional indexing enables efficient traversal in both directions.
"""

import json
import ast
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class SchemaNode:
    idx: int
    content: Tuple[str, str, str]  # (head_type, relation, tail_type)
    frequency: int = 0
    embedding: Optional[List[float]] = None
    fact_indices: List[int] = field(default_factory=list)


@dataclass
class FactNode:
    idx: int
    content: Tuple[str, str, str]  # (head, relation, tail)
    embedding: Optional[List[float]] = None
    schema_idx: int = -1
    passage_indices: List[int] = field(default_factory=list)


@dataclass
class PassageNode:
    idx: int
    chunk_id: str
    content: str
    embedding: Optional[List[float]] = None
    fact_indices: List[int] = field(default_factory=list)


class ThreeLayerMemory:
    """Three-layer memory with bidirectional indexing."""

    def __init__(self):
        self.schema_layer: List[SchemaNode] = []
        self.fact_layer: List[FactNode] = []
        self.passage_layer: List[PassageNode] = []
        self._schema_to_idx: Dict[Tuple[str, str, str], int] = {}
        self._fact_to_idx: Dict[Tuple[str, str, str], int] = {}
        self._chunk_id_to_idx: Dict[str, int] = {}

    def _get_or_create_schema(self, ontology: Tuple[str, str, str]) -> int:
        if ontology in self._schema_to_idx:
            return self._schema_to_idx[ontology]
        idx = len(self.schema_layer)
        self.schema_layer.append(SchemaNode(idx=idx, content=ontology))
        self._schema_to_idx[ontology] = idx
        return idx

    def _get_or_create_fact(self, triple: Tuple[str, str, str], schema_idx: int) -> int:
        if triple in self._fact_to_idx:
            return self._fact_to_idx[triple]
        idx = len(self.fact_layer)
        self.fact_layer.append(FactNode(idx=idx, content=triple, schema_idx=schema_idx))
        self._fact_to_idx[triple] = idx
        return idx

    def _get_or_create_passage(self, chunk_id: str, passage_text: str) -> int:
        if chunk_id in self._chunk_id_to_idx:
            return self._chunk_id_to_idx[chunk_id]
        idx = len(self.passage_layer)
        self.passage_layer.append(PassageNode(idx=idx, chunk_id=chunk_id, content=passage_text))
        self._chunk_id_to_idx[chunk_id] = idx
        return idx

    def build_from_openie_results(self, data: Dict[str, Any]) -> None:
        """Build three-layer memory from OpenIE-formatted data."""
        docs = data.get("docs", [])
        logger.info(f"Building memory from {len(docs)} docs...")

        for doc in docs:
            chunk_id = str(doc.get("idx", doc.get("chunk_id", "")))
            passage_text = doc.get("passage", doc.get("chunk_text", ""))
            triple_ont_map = doc.get("extracted_triple_ontology") or {}

            if not isinstance(triple_ont_map, dict) or not triple_ont_map:
                continue

            passage_idx = self._get_or_create_passage(chunk_id, passage_text)

            for triple_key, ontology in triple_ont_map.items():
                try:
                    triple_tuple = ast.literal_eval(triple_key)
                    if not (isinstance(triple_tuple, tuple) and len(triple_tuple) == 3):
                        continue
                except Exception:
                    continue

                if not (isinstance(ontology, list) and len(ontology) == 3):
                    continue
                ontology_tuple = tuple(ontology)

                schema_idx = self._get_or_create_schema(ontology_tuple)
                fact_idx = self._get_or_create_fact(triple_tuple, schema_idx)

                # Bidirectional links
                if fact_idx not in self.schema_layer[schema_idx].fact_indices:
                    self.schema_layer[schema_idx].fact_indices.append(fact_idx)
                if passage_idx not in self.fact_layer[fact_idx].passage_indices:
                    self.fact_layer[fact_idx].passage_indices.append(passage_idx)
                if fact_idx not in self.passage_layer[passage_idx].fact_indices:
                    self.passage_layer[passage_idx].fact_indices.append(fact_idx)

        # Count schema frequencies
        for node in self.schema_layer:
            node.frequency = len(node.fact_indices)

        logger.info(f"Memory built: {len(self.schema_layer)} schemas, "
                     f"{len(self.fact_layer)} facts, {len(self.passage_layer)} passages")

    # ── Query methods ───────────────────────────────────────────────────

    def get_schema_by_idx(self, idx: int) -> Optional[SchemaNode]:
        return self.schema_layer[idx] if 0 <= idx < len(self.schema_layer) else None

    def get_fact_by_idx(self, idx: int) -> Optional[FactNode]:
        return self.fact_layer[idx] if 0 <= idx < len(self.fact_layer) else None

    def get_passage_by_idx(self, idx: int) -> Optional[PassageNode]:
        return self.passage_layer[idx] if 0 <= idx < len(self.passage_layer) else None

    def get_facts_by_schema(self, schema_idx: int) -> List[FactNode]:
        schema = self.get_schema_by_idx(schema_idx)
        if schema is None:
            return []
        return [self.fact_layer[i] for i in schema.fact_indices]

    def get_passages_by_fact(self, fact_idx: int) -> List[PassageNode]:
        fact = self.get_fact_by_idx(fact_idx)
        if fact is None:
            return []
        return [self.passage_layer[i] for i in fact.passage_indices]

    def get_facts_by_passage(self, passage_idx: int) -> List[FactNode]:
        passage = self.get_passage_by_idx(passage_idx)
        if passage is None:
            return []
        return [self.fact_layer[i] for i in passage.fact_indices]

    def get_schema_by_fact(self, fact_idx: int) -> Optional[SchemaNode]:
        fact = self.get_fact_by_idx(fact_idx)
        if fact is None:
            return None
        return self.get_schema_by_idx(fact.schema_idx)

    def get_sibling_facts(self, fact_idx: int) -> List[FactNode]:
        """Get all facts sharing the same schema as the given fact."""
        schema = self.get_schema_by_fact(fact_idx)
        if schema is None:
            return []
        return [self.fact_layer[i] for i in schema.fact_indices if i != fact_idx]

    # ── Serialization ───────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_layer": [
                {"idx": n.idx, "content": list(n.content), "frequency": n.frequency,
                 "embedding": n.embedding, "fact_indices": n.fact_indices}
                for n in self.schema_layer
            ],
            "fact_layer": [
                {"idx": n.idx, "content": list(n.content), "embedding": n.embedding,
                 "schema_idx": n.schema_idx, "passage_indices": n.passage_indices}
                for n in self.fact_layer
            ],
            "passage_layer": [
                {"idx": n.idx, "chunk_id": n.chunk_id, "content": n.content,
                 "embedding": n.embedding, "fact_indices": n.fact_indices}
                for n in self.passage_layer
            ],
            "stats": {
                "num_schemas": len(self.schema_layer),
                "num_facts": len(self.fact_layer),
                "num_passages": len(self.passage_layer),
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ThreeLayerMemory":
        mem = cls()
        for item in data.get("schema_layer", []):
            node = SchemaNode(idx=item["idx"], content=tuple(item["content"]),
                              frequency=item.get("frequency", 0),
                              embedding=item.get("embedding"),
                              fact_indices=item.get("fact_indices", []))
            mem.schema_layer.append(node)
            mem._schema_to_idx[node.content] = node.idx

        for item in data.get("fact_layer", []):
            node = FactNode(idx=item["idx"], content=tuple(item["content"]),
                            embedding=item.get("embedding"),
                            schema_idx=item.get("schema_idx", -1),
                            passage_indices=item.get("passage_indices", []))
            mem.fact_layer.append(node)
            mem._fact_to_idx[node.content] = node.idx

        for item in data.get("passage_layer", []):
            node = PassageNode(idx=item["idx"], chunk_id=item["chunk_id"],
                               content=item["content"], embedding=item.get("embedding"),
                               fact_indices=item.get("fact_indices", []))
            mem.passage_layer.append(node)
            mem._chunk_id_to_idx[node.chunk_id] = node.idx

        return mem

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"Memory saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ThreeLayerMemory":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        mem = cls.from_dict(data)
        logger.info(f"Memory loaded: {len(mem.schema_layer)} schemas, "
                     f"{len(mem.fact_layer)} facts, {len(mem.passage_layer)} passages")
        return mem
