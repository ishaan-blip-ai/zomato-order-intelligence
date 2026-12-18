"""Part D -- rebuild the persisted Chroma retrieval index with one command.

    PYTHONPATH=. python scripts/partD_build_index.py

The chroma_store/ folder is gitignored, so this script reconstructs it from
help_center.json. Prints the collection count and a metadata-filtered query.
"""
from __future__ import annotations

from app import assistant as A

count = A.build_index()
print("Chroma collection rebuilt:", A.COLLECTION, "| documents:", count)
refund_only = A.dense_retrieve("refund for a cancelled order", k=3, where={"category": "RF"})
print("Metadata-filtered query (category=RF), top 3:")
for doc_id, sim in refund_only:
    print(f"  {doc_id}  similarity={sim:.4f}")
