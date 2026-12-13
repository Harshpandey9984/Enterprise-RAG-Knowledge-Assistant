from __future__ import annotations

import argparse

import httpx
from app.eval.dataset import EVAL_DOCUMENTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed sample enterprise documents into the RAG API.")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API base URL")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing documents before seeding.",
    )
    args = parser.parse_args()

    is_local = "localhost" in args.base_url or "127.0.0.1" in args.base_url
    with httpx.Client(base_url=args.base_url, timeout=600.0, trust_env=not is_local) as client:
        if args.reset:
            existing = client.get("/api/v1/documents").json().get("documents", [])
            for doc in existing:
                client.delete(f"/api/v1/documents/{doc['id']}").raise_for_status()
            print(f"Deleted {len(existing)} existing documents.")
        for doc in EVAL_DOCUMENTS:
            files = {"file": (doc.filename, doc.content.encode("utf-8"), "text/plain")}
            resp = client.post("/api/v1/documents", files=files)
            resp.raise_for_status()
            data = resp.json()
            print(
                f"Uploaded {doc.filename}: chunks={data['document']['chunk_count']}, "
                f"dedup={data['deduplicated']}, corpus_v={data['corpus_version']}"
            )


if __name__ == "__main__":
    main()
