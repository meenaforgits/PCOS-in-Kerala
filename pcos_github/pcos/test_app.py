from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
BASE = dict(age=28, weight_kg=60, height_cm=158, waist_in=33, hip_in=37, cycle_irregular=0,
            period_days=5, weight_gain=0, hair_growth=0, skin_darkening=0, hair_loss=0,
            pimples=0, fast_food=0, exercise=1)
LABS = dict(follicles_left=4, follicles_right=4, endometrium_mm=8, amh=2.5, fsh=5, lh=3)
HIGH = dict(cycle_irregular=1, weight_gain=1, hair_growth=1, skin_darkening=1, pimples=1)


def score(kind, data):
    r = client.post(f"/predict/{kind}", json=data)
    assert r.status_code == 200, r.text
    return r.json()["score"]


def test_direction():
    assert score("screening", {**BASE, **HIGH}) > score("screening", BASE)
    high = {**BASE, **LABS, **HIGH, "follicles_left": 14, "follicles_right": 15, "amh": 9}
    assert score("clinical", high) > score("clinical", {**BASE, **LABS})


def test_rejects_bad_input():
    assert client.post("/predict/screening", json={**BASE, "age": 5}).status_code == 422
    assert client.post("/predict/screening", json={"age": 28}).status_code == 422
