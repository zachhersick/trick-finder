import os
import tempfile

os.environ.setdefault("TRICKFINDER_DATA", tempfile.mkdtemp(prefix="tf-test-"))
os.environ.setdefault("TRICKFINDER_MODELS", tempfile.mkdtemp(prefix="tf-models-"))  # heuristic only

from fastapi.testclient import TestClient  # noqa: E402

from trickfinder.api.main import app  # noqa: E402

client = TestClient(app)


def test_taxonomy_and_compose():
    tax = client.get("/api/taxonomy").json()
    assert "japan" in tax["heads"]["grab"]
    r = client.post("/api/compose", json={"components": {"spin": 360, "grab": "japan"}}).json()
    assert r["name"] == "Japan 3"


def test_clip_label_flow():
    from trickfinder.api.main import store
    vid = store.add_video("nowhere.mp4", title="t")
    cid = store.add_clip(vid, 1.0, 3.0, None, transcript="japan three")
    r = client.put(f"/api/clips/{cid}", json={"components": {"spin": 360, "grab": "japan"},
                                              "status": "confirmed"})
    assert r.status_code == 200
    clips = client.get("/api/clips", params={"status": "confirmed"}).json()
    assert clips[0]["name"] == "Japan 3"


def test_manual_clip_create():
    from trickfinder.api.main import store
    vid = store.add_video("nowhere.mp4", title="manual")
    r = client.post("/api/clips", json={"video_id": vid, "start": 4.2, "end": 7.0,
                                        "components": {"spin": 540, "grab": "mute"}})
    assert r.status_code == 200 and r.json()["name"] == "Mute 5 Switch"
    assert client.post("/api/clips", json={"video_id": vid, "start": 7, "end": 4,
                                           "components": {}}).status_code == 400
    assert client.post("/api/clips", json={"video_id": "nope", "start": 1, "end": 2,
                                           "components": {}}).status_code == 404
    mine = [c for c in client.get("/api/clips", params={"status": "confirmed"}).json() if c["id"] == r.json()["id"]]
    assert mine and mine[0]["origin"] == "manual"
