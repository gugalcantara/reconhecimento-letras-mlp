"""
modelo.py — shim de compatibilidade.
A lógica principal está em src/modelo.py.
"""
from src.modelo import (  # noqa: F401
    TODAS_LETRAS, LETRAS_MAIUSCULAS, LETRAS_MINUSCULAS,
    IMG_SIZE, MODEL_PATH,
    gerar_imagem, gerar_dataset,
    treinar, carregar_modelo, prever,
)
