"""
Conflict detection and resolution for FLUXGRAPHRAG.

Detects mutual, temporal, and granularity conflicts between extracted triples,
then uses LLM to resolve them.
"""

import json
import re
import threading
from typing import Dict, List, Tuple, Any, Optional
from string import Template

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


# ── Conflict detection prompt ───────────────────────────────────────────

CONFLICT_DETECTION_SYSTEM = """You are an expert fact checker. Given a target triple and a list of related triples.

Your task:
Detect whether target triple conflicts with any triple in the list of related triples, and classify conflicts into three types:
(1) mutual conflict (mutual exclusivity / one-to-one relations)
(2) Temporal conflict (time-dependent facts; conflicts arise when time scopes overlap or are missing)
(3) Granularity conflict (different levels of specificity; may be compatible via containment/hypernymy)

Output a JSON object with:
{
  "has_conflict": true/false,
  "conflicts": [{"triple1": ["h","r","t"], "triple2": ["h","r","t"], "conflict_reason": "why"}],
  "conflicting_triple_ids": ["id1", "id2"]
}
If no conflicts, return has_conflict=false with empty arrays."""

CONFLICT_DETECTION_USER = """Analyze the following triples for conflicts.

Target Triple:
${target_triple}

Related Triples:
${related_triples}

JSON payload:"""

CONFLICT_RESOLUTION_SYSTEM = """You are an expert knowledge graph curator. Given conflicting triples and their source passages, resolve the conflicts.

Strategies:
1. Mutual: Keep the correct triple, discard the incorrect one(s)
2. Temporal: Add time context to the relation to distinguish facts
3. Granularity: Add granularity info to clarify scope; both can be kept if compatible

Output a JSON object:
{
  "resolved_triples": [{"original_triple": ["h","r","t"], "triple_id": "id", "conflict_type": "mutual|temporal|granularity", "resolution": "kept|discarded|modified", "resolved_triple": ["h","r","t"] or null, "reason": "why"}],
  "unresolved_conflicts": [{"triple_ids": ["id1","id2"], "reason": "why unresolved"}],
  "summary": "brief summary"
}"""

CONFLICT_RESOLUTION_USER = """Resolve the following conflicting triples using their source passages.

Conflicting Triples and Their Sources:
${conflicting_triples_with_sources}

JSON payload:"""


# ── JSON parsing helper ─────────────────────────────────────────────────

def _parse_json_response(text: str) -> Optional[dict]:
    """Extract JSON object from LLM response."""
    text = text.strip()
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ── Core functions ──────────────────────────────────────────────────────

def check_conflict_with_llm(
    target_triple: List[str],
    target_triple_id: str,
    related_triples: List[Dict[str, Any]],
    llm_model,
) -> Dict[str, Any]:
    """Use LLM to detect conflicts between target triple and related triples."""
    related_str = ""
    for i, rt in enumerate(related_triples, 1):
        triple = rt.get("triple", [])
        rt_id = rt.get("id", "unknown")
        related_str += f"Triple {i} (ID: {rt_id}): {triple}\n"

    user_prompt = Template(CONFLICT_DETECTION_USER).substitute(
        target_triple=str(target_triple),
        related_triples=related_str.strip(),
    )

    messages = [
        {"role": "system", "content": CONFLICT_DETECTION_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response, metadata = llm_model.infer(messages)
        result = _parse_json_response(response)
        if result is None:
            return {"has_conflict": False, "conflicts": [], "conflicting_triple_ids": []}

        result.setdefault("has_conflict", False)
        result.setdefault("conflicts", [])
        result.setdefault("conflicting_triple_ids", [])
        return result

    except Exception as e:
        logger.warning(f"Conflict detection LLM call failed: {e}")
        return {"has_conflict": False, "conflicts": [], "conflicting_triple_ids": []}


def resolve_single_conflict(
    target_triple: Tuple[str, str, str],
    conflicting_triples: List[Tuple[Tuple[str, str, str], str]],
    source_passages: Dict[str, str],
    llm_model,
) -> Dict[str, Any]:
    """Resolve a single conflict using LLM with source passages."""
    conflicting_str = ""
    all_ids = []

    target_id = "target_triple"
    target_passage = source_passages.get(target_id, "")
    conflicting_str += f"Triple: {target_triple}\nID: {target_id}\nSource: {target_passage}\n\n"
    all_ids.append(target_id)

    for i, (triple, triple_id) in enumerate(conflicting_triples, 1):
        passage = source_passages.get(triple_id, "No source available")
        conflicting_str += f"Triple {i+1}: {triple}\nID: {triple_id}\nSource: {passage}\n\n"
        all_ids.append(triple_id)

    user_prompt = Template(CONFLICT_RESOLUTION_USER).substitute(
        conflicting_triples_with_sources=conflicting_str.strip(),
    )

    messages = [
        {"role": "system", "content": CONFLICT_RESOLUTION_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response, metadata = llm_model.infer(messages)
        result = _parse_json_response(response)
        if result is None:
            return {
                "resolved_triples": [],
                "unresolved_conflicts": [{"triple_ids": all_ids, "reason": "JSON parse failed"}],
                "summary": "Resolution failed: could not parse LLM response",
            }
        return result

    except Exception as e:
        logger.warning(f"Conflict resolution failed: {e}")
        return {
            "resolved_triples": [],
            "unresolved_conflicts": [{"triple_ids": all_ids, "reason": str(e)}],
            "summary": f"Resolution failed: {e}",
        }


# ── ConflictResolver class ──────────────────────────────────────────────

class ConflictResolver:
    """Detects and resolves conflicts when schema frequency exceeds threshold."""

    def __init__(
        self,
        llm_model,
        schema_frequency_threshold: int = 1,
    ):
        self.llm_model = llm_model
        self.schema_frequency_threshold = schema_frequency_threshold
        self._lock = threading.Lock()
        self._processed_schemas: set = set()
        self._all_triples: List[Dict] = []  # [{triple, schema, chunk_id, passage}, ...]

    def add_triples(self, triples_with_schema: List[Dict]) -> None:
        """Store triples for conflict checking."""
        with self._lock:
            self._all_triples.extend(triples_with_schema)

    def detect_and_resolve(self) -> Dict[str, Any]:
        """Run conflict detection and resolution on all stored triples.

        Returns dict with resolved_triples, unresolved_conflicts, summary.
        """
        if not self._all_triples:
            return {"resolved_triples": [], "unresolved_conflicts": [], "summary": "No triples to check"}

        # Group by schema
        schema_groups: Dict[Tuple, List[Dict]] = {}
        for item in self._all_triples:
            schema = tuple(item["schema"]) if isinstance(item["schema"], list) else item["schema"]
            schema_groups.setdefault(schema, []).append(item)

        all_conflicts = []
        schemas_with_conflicts = []

        for schema, triples in schema_groups.items():
            if len(triples) < 2:
                continue
            if schema in self._processed_schemas:
                continue

            logger.info(f"Checking schema {schema} ({len(triples)} facts)...")
            self._processed_schemas.add(schema)

            # Check each triple against others in same schema
            for i, item in enumerate(triples):
                related = [
                    {"triple": list(t["triple"]), "id": t.get("chunk_id", str(j))}
                    for j, t in enumerate(triples) if j != i
                ]

                result = check_conflict_with_llm(
                    target_triple=list(item["triple"]),
                    target_triple_id=item.get("chunk_id", str(i)),
                    related_triples=related,
                    llm_model=self.llm_model,
                )

                if result.get("has_conflict"):
                    all_conflicts.append({
                        "schema": schema,
                        "target_triple": item["triple"],
                        "conflicts": result["conflicts"],
                    })
                    schemas_with_conflicts.append(schema)

        if not all_conflicts:
            return {"resolved_triples": [], "unresolved_conflicts": [], "summary": "No conflicts found"}

        logger.info(f"Found {len(all_conflicts)} conflicts across {len(schemas_with_conflicts)} schemas")

        # Resolve conflicts
        resolved = []
        unresolved = []
        for conflict in all_conflicts:
            target = conflict["target_triple"]
            source_passages = {}
            for item in self._all_triples:
                if item["triple"] == target:
                    source_passages["target_triple"] = item.get("passage", "")
                for c in conflict["conflicts"]:
                    t2 = tuple(c.get("triple2", []))
                    if tuple(item["triple"]) == t2:
                        source_passages[item.get("chunk_id", "")] = item.get("passage", "")

            conflicting_tuples = [
                (tuple(c.get("triple2", [])), c.get("triple2_id", str(i)))
                for i, c in enumerate(conflict["conflicts"])
            ]

            resolution = resolve_single_conflict(
                target_triple=target,
                conflicting_triples=conflicting_tuples,
                source_passages=source_passages,
                llm_model=self.llm_model,
            )

            resolved.extend(resolution.get("resolved_triples", []))
            unresolved.extend(resolution.get("unresolved_conflicts", []))

        return {
            "resolved_triples": resolved,
            "unresolved_conflicts": unresolved,
            "summary": f"Found {len(all_conflicts)} conflicts, resolved {len(resolved)}, "
                       f"unresolved {len(unresolved)}",
        }
