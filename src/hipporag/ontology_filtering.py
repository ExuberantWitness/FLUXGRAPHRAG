"""
Ontology filtering for FLUXGRAPHRAG.

Groups extracted triples by schema (head_type, relation, tail_type),
removes low-frequency schemas, and enriches chunks with ontology metadata.
"""

import ast
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Any

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_ontology_stats(
    docs: List[Dict[str, Any]]
) -> Tuple[Counter, Dict, Dict]:
    """
    Build ontology statistics from docs.

    Returns:
        ontology_counter: (head_type, relation, tail_type) -> count
        ontology_to_triples: ontology -> [(doc_idx, triple_key), ...]
        triple_latest_ontology: triple_key_str -> ontology_tuple
    """
    triple_latest_ontology: Dict[str, Tuple[str, str, str]] = {}
    triple_occurrences: Dict[str, List[int]] = defaultdict(list)

    for doc_idx, doc in enumerate(docs):
        triple_ont_map = doc.get("extracted_triple_ontology") or {}
        if not isinstance(triple_ont_map, dict):
            continue
        for triple_key, ontology in triple_ont_map.items():
            if not (isinstance(ontology, list) and len(ontology) == 3
                    and all(isinstance(x, str) for x in ontology)):
                continue
            triple_latest_ontology[triple_key] = tuple(ontology)
            triple_occurrences[triple_key].append(doc_idx)

    ontology_counter: Counter = Counter()
    ontology_to_triples: Dict[Tuple[str, str, str], List[Tuple[int, str]]] = defaultdict(list)

    for triple_key, ontology_tuple in triple_latest_ontology.items():
        for doc_idx in triple_occurrences.get(triple_key, []):
            ontology_counter[ontology_tuple] += 1
            ontology_to_triples[ontology_tuple].append((doc_idx, triple_key))

    logger.info(f"Found {len(ontology_counter)} unique ontologies")
    return ontology_counter, ontology_to_triples, triple_latest_ontology


def _remove_triple_from_doc(doc: Dict[str, Any], triple_key: str) -> bool:
    """Remove a triple from a doc's ontology dict and triples list."""
    triple_ont_map = doc.get("extracted_triple_ontology") or {}
    if isinstance(triple_ont_map, dict) and triple_key in triple_ont_map:
        del triple_ont_map[triple_key]
        doc["extracted_triple_ontology"] = triple_ont_map

    triples = doc.get("extracted_triples")
    if not isinstance(triples, list):
        return False

    try:
        triple_tuple = ast.literal_eval(triple_key)
        if isinstance(triple_tuple, tuple) and len(triple_tuple) == 3:
            triple_list = list(triple_tuple)
        else:
            return False
    except Exception:
        return False

    for i, triple in enumerate(triples):
        if (isinstance(triple, list) and len(triple) == 3
                and all(isinstance(x, str) for x in triple) and triple == triple_list):
            del triples[i]
            doc["extracted_triples"] = triples
            return True
    return False


def _add_chunk_extra_fields(doc: Dict[str, Any]) -> None:
    """Add unique_ontologies and entity_mapping to a chunk doc."""
    triple_ont_map = doc.get("extracted_triple_ontology") or {}
    if not isinstance(triple_ont_map, dict):
        doc["unique_ontologies"] = []
        doc["entity_mapping"] = []
        return

    unique_ontos = set()
    entity_mapping = []

    for triple_key, ontology in triple_ont_map.items():
        if not (isinstance(ontology, list) and len(ontology) == 3):
            continue
        onto_tuple = tuple(ontology)
        unique_ontos.add(onto_tuple)

        try:
            triple_tuple = ast.literal_eval(triple_key)
            if not (isinstance(triple_tuple, tuple) and len(triple_tuple) == 3):
                continue
        except Exception:
            continue

        entity_mapping.append({"type": onto_tuple[0], "entity": triple_tuple[0]})
        entity_mapping.append({"type": onto_tuple[2], "entity": triple_tuple[2]})

    doc["unique_ontologies"] = [list(o) for o in unique_ontos]
    doc["entity_mapping"] = entity_mapping


def filter_low_frequency_ontology(
    data: Dict[str, Any], min_count: int = 2
) -> Dict[str, Any]:
    """Remove ontologies appearing fewer than min_count times."""
    docs = data.get("docs", [])
    if not isinstance(docs, list):
        raise ValueError("'docs' must be a list")

    ontology_counter, ontology_to_triples, triple_latest_ontology = build_ontology_stats(docs)

    # Unify ontology assignments to "final" version
    for doc in docs:
        triple_ont_map = doc.get("extracted_triple_ontology") or {}
        if not isinstance(triple_ont_map, dict):
            continue
        for triple_key in list(triple_ont_map.keys()):
            ontology_tuple = triple_latest_ontology.get(triple_key)
            if ontology_tuple is not None:
                triple_ont_map[triple_key] = list(ontology_tuple)
        doc["extracted_triple_ontology"] = triple_ont_map

    total_ont = len(ontology_counter)
    total_instances = sum(ontology_counter.values())
    logger.info(f"Original: {total_ont} unique ontologies, {total_instances} instances")

    # Find and remove low-frequency ontologies
    to_remove = {ont for ont, cnt in ontology_counter.items() if cnt < min_count}
    logger.info(f"Removing {len(to_remove)} ontologies with frequency < {min_count}")

    deleted_count = 0
    for ontology in to_remove:
        for doc_idx, triple_key in ontology_to_triples.get(ontology, []):
            if 0 <= doc_idx < len(docs):
                if _remove_triple_from_doc(docs[doc_idx], triple_key):
                    deleted_count += 1

    logger.info(f"Removed {deleted_count} triple instances, "
                f"remaining {total_ont - len(to_remove)} ontologies")

    # Enrich chunks with extra fields
    for doc in docs:
        _add_chunk_extra_fields(doc)

    return data
