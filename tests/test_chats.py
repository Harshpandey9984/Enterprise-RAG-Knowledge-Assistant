from __future__ import annotations

from fastapi.testclient import TestClient


def test_chat_history_lifecycle_and_search(test_client: TestClient) -> None:
    created = test_client.post(
        "/api/v1/chats",
        json={"title": "New Research Chat", "mode": "hybrid_rerank", "general_fallback": True},
    )
    assert created.status_code == 201
    sid = created.json()["id"]

    t1 = test_client.post(
        f"/api/v1/chats/{sid}/turns",
        json={
            "question": "Explain Cristiano Ronaldo vs Ronaldo Nazario",
            "answer": "Detailed comparison of both legends including Ballon d'Or stats.",
            "answer_source": "general_llm",
            "mode": "hybrid_rerank",
            "corpus_version": 3,
        },
    )
    assert t1.status_code == 200
    assert t1.json()["title"].startswith("Explain Cristiano Ronaldo")
    assert len(t1.json()["messages"]) == 2

    t2 = test_client.post(
        f"/api/v1/chats/{sid}/turns",
        json={
            "question": "Compare their FIFA World Cup goals",
            "answer": "Ronaldo Nazario scored 15 World Cup goals; Cristiano scored 8.",
            "answer_source": "general_llm",
            "mode": "hybrid_rerank",
        },
    )
    assert t2.status_code == 200
    assert len(t2.json()["messages"]) == 4

    # Second session for search differentiation
    test_client.post(
        "/api/v1/chats/session-pg/turns",
        json={
            "question": "pgvector HNSW tuning parameters",
            "answer": "Set m=16 and ef_construction=64.",
            "answer_source": "rag",
        },
    )

    listed = test_client.get("/api/v1/chats")
    assert listed.status_code == 200
    assert listed.json()["total"] == 2

    # Search matches inside message body ("15 World Cup goals")
    matched = test_client.get("/api/v1/chats", params={"q": "world cup"})
    assert matched.status_code == 200
    assert matched.json()["total"] == 1
    assert matched.json()["sessions"][0]["id"] == sid

    # Reload full thread to resume conversation
    loaded = test_client.get(f"/api/v1/chats/{sid}")
    assert loaded.status_code == 200
    assert [m["role"] for m in loaded.json()["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    # Rename & Delete
    renamed = test_client.patch(f"/api/v1/chats/{sid}", json={"title": "Football Legends Research"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Football Legends Research"

    deleted = test_client.delete(f"/api/v1/chats/{sid}")
    assert deleted.status_code == 204
    assert test_client.get(f"/api/v1/chats/{sid}").status_code == 404
