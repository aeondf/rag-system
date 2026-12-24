from uuid import UUID

from qdrant_client import models


def visible_in(collection_ids: list[UUID]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="collection_id",
                match=models.MatchAny(any=[str(c) for c in collection_ids]),
            ),
            models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
        ]
    )


def match_value(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))
