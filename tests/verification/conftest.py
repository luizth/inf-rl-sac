"""Fixtures da suíte de verificação (ver docs/verificacao.md)."""

import pytest


@pytest.fixture(autouse=True)
def _datasets_in_tmp(tmp_path, monkeypatch):
    # Os datasets D_πo são gravados em ./datasets: cada teste usa um diretório próprio.
    monkeypatch.chdir(tmp_path)
