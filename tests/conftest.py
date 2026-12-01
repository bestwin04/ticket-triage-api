import pytest
from fastapi.testclient import TestClient
from triage import model as M
from triage.api import create_app


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    res = M.train()
    M.save(res, d)
    return res, d


@pytest.fixture()
def client(trained):
    return TestClient(create_app(str(trained[1])))
