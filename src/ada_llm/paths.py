"""Caminhos estáveis do projeto, independente do módulo chamado."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAIDA = PROJECT_ROOT / "saida"
DATASET_DIR = PROJECT_ROOT / "dataset"
