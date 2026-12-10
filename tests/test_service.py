import pytest
from fastapi.testclient import TestClient

import service.app as service_app
from conftest import build_search


@pytest.fixture
def app(monkeypatch, test_settings):
    monkeypatch.setattr(service_app.SimilaritySearch, "load", lambda settings: build_search(test_settings))
    return service_app.create_app(search_settings=test_settings)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def test_returns_similar_ids(client):
    response = client.get("/find_similar_products", params={"product_id": "query", "num_similar": 3})
    assert response.status_code == 200
    assert len(response.json()) == 3
    assert "query" not in response.json()


def test_num_similar_defaults_to_ten(client):
    default = client.get("/find_similar_products", params={"product_id": "query"})
    explicit = client.get("/find_similar_products", params={"product_id": "query", "num_similar": 10})
    assert default.status_code == 200
    assert default.json() == explicit.json()


def test_unknown_product_is_404(client):
    response = client.get("/find_similar_products", params={"product_id": "no_such_product"})
    assert response.status_code == 404
    assert "no_such_product" in response.json()["detail"]


@pytest.mark.parametrize("params", [{"product_id": "query", "num_similar": 0}, {"product_id": "query", "num_similar": 51}, {"num_similar": 5}, {"product_id": "", "num_similar": 5}])
def test_invalid_parameters_are_422(client, params):
    assert client.get("/find_similar_products", params=params).status_code == 422


def test_health_and_ready_after_loading(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_search_before_loading_is_503(app):
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.get("/find_similar_products", params={"product_id": "query"}).status_code == 503


def test_metrics_are_exposed(client):
    client.get("/find_similar_products", params={"product_id": "query"})
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_request_duration_seconds" in response.text
    assert "search_duration_seconds" in response.text
