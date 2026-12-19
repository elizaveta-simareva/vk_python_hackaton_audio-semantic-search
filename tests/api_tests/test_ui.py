"""Smoke-тесты веб-интерфейса."""
from __future__ import annotations


async def test_ui_serves_index(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Поиск по видеолекциям" in r.text


async def test_ui_serves_static_assets(client):
    for path in ("/app.js", "/style.css"):
        r = await client.get(path)
        assert r.status_code == 200, path
        assert r.text.strip(), path


async def test_ui_does_not_shadow_api(client):
    # /api/* должен работать, даже когда UI смонтирован на корень.
    r = await client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
