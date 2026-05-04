"""
src/modelo.py
─────────────
Geração de dados sintéticos, treino e predição do classificador de letras.
Sem downloads externos — tudo gerado localmente com PIL.
"""

import os
import numpy as np
import joblib
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
)

# ── Constantes ────────────────────────────────────────────────────────────────

LETRAS_MAIUSCULAS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LETRAS_MINUSCULAS = list("abcdefghijklmnopqrstuvwxyz")
TODAS_LETRAS      = LETRAS_MAIUSCULAS + LETRAS_MINUSCULAS

IMG_SIZE = 28

# Caminho absoluto para o arquivo de modelo, independente do diretório de execução
_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(_ROOT, "models", "modelo_letras.joblib")

_CHAVES_OBRIGATORIAS = {
    "modelo", "acc_teste", "f1_macro", "recall_macro", "precision_macro",
    "f1_por_classe", "recall_por_classe", "prec_por_classe",
    "y_test", "y_pred", "epocas", "n_por_classe",
}


# ── Geração de imagens ────────────────────────────────────────────────────────

def _carregar_fonte(px):
    candidatas = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ]
    for c in candidatas:
        try:
            return ImageFont.truetype(c, size=px)
        except Exception:
            pass
    # Pillow >= 10.1 aceita size; versões antigas ignoram o parâmetro
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def gerar_imagem(letra, variacao=True, semente=None):
    """
    Gera uma imagem 28×28 de uma letra.
    Retorna numpy array uint8 (fundo branco = 255, letra preta = 0).
    """
    if semente is not None:
        np.random.seed(semente)

    px    = int(IMG_SIZE * (np.random.uniform(0.52, 0.80) if variacao else 0.65))
    fonte = _carregar_fonte(px)
    img   = Image.new("L", (IMG_SIZE, IMG_SIZE), color=255)
    draw  = ImageDraw.Draw(img)

    try:
        bb = draw.textbbox((0, 0), letra, font=fonte)
        x  = (IMG_SIZE - (bb[2] - bb[0])) // 2 - bb[0]
        y  = (IMG_SIZE - (bb[3] - bb[1])) // 2 - bb[1]
    except Exception:
        x, y = IMG_SIZE // 5, IMG_SIZE // 5

    if variacao:
        x += int(np.random.uniform(-3, 3))
        y += int(np.random.uniform(-3, 3))

    draw.text((x, y), letra, fill=0, font=fonte)
    arr = np.array(img, dtype=np.float32)

    if variacao:
        arr = np.clip(arr + np.random.normal(0, 14, arr.shape), 0, 255)
        arr = np.array(
            Image.fromarray(arr.astype(np.uint8)).rotate(
                np.random.uniform(-14, 14), fillcolor=255
            ),
            dtype=np.float32,
        )
        if np.random.rand() < 0.35:
            arr = np.array(
                Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)),
                dtype=np.float32,
            )

    return arr.astype(np.uint8)


# ── Dataset ───────────────────────────────────────────────────────────────────

def gerar_dataset(n_por_classe, callback=None):
    X, y = [], []
    for idx, letra in enumerate(TODAS_LETRAS):
        for i in range(n_por_classe):
            img = gerar_imagem(letra, variacao=True, semente=idx * 10_000 + i)
            X.append(img.flatten().astype(np.float32) / 255.0)
            y.append(idx)
        if callback:
            callback(idx + 1, len(TODAS_LETRAS))
    return np.array(X), np.array(y)


# ── Treino ────────────────────────────────────────────────────────────────────

def treinar(n_por_classe=200, callback=None, fase_callback=None):
    """
    Gera o dataset, treina o MLP e salva todas as métricas em disco.
    fase_callback(msg) é chamado entre a geração de dados e o modelo.fit(),
    permitindo atualizar a UI durante a fase de treino (operação bloqueante).
    Retorna dict com as métricas principais.
    """
    X, y = gerar_dataset(n_por_classe, callback=callback)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    if fase_callback:
        fase_callback("Treinando rede neural... (pode levar alguns minutos)")

    modelo = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=300,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=20,
        validation_fraction=0.10,
        verbose=False,
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    # Métricas globais
    acc_treino  = float(modelo.score(X_train, y_train))
    acc_teste   = float(accuracy_score(y_test, y_pred))
    f1_macro    = float(f1_score(y_test, y_pred, average="macro",    zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_macro   = float(recall_score(y_test, y_pred, average="macro",    zero_division=0))
    rec_wei     = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    pre_macro   = float(precision_score(y_test, y_pred, average="macro",    zero_division=0))
    pre_wei     = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))

    # Métricas por classe
    f1_por_classe     = f1_score(y_test, y_pred, average=None, zero_division=0).tolist()
    recall_por_classe = recall_score(y_test, y_pred, average=None, zero_division=0).tolist()
    prec_por_classe   = precision_score(y_test, y_pred, average=None, zero_division=0).tolist()

    relatorio_txt = classification_report(
        y_test, y_pred,
        target_names=TODAS_LETRAS,
        digits=3,
        zero_division=0,
    )

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({
        "modelo":             modelo,
        "n_por_classe":       n_por_classe,
        "epocas":             modelo.n_iter_,
        "loss_curve":         modelo.loss_curve_,
        "acc_treino":         acc_treino,
        "acc_teste":          acc_teste,
        "f1_macro":           f1_macro,
        "f1_weighted":        f1_weighted,
        "recall_macro":       rec_macro,
        "recall_weighted":    rec_wei,
        "precision_macro":    pre_macro,
        "precision_weighted": pre_wei,
        "f1_por_classe":      f1_por_classe,
        "recall_por_classe":  recall_por_classe,
        "prec_por_classe":    prec_por_classe,
        "y_test":             y_test.tolist(),
        "y_pred":             y_pred.tolist(),
        "relatorio_txt":      relatorio_txt,
    }, MODEL_PATH)

    return {
        "acc_treino":   acc_treino,
        "acc_teste":    acc_teste,
        "f1_macro":     f1_macro,
        "recall_macro": rec_macro,
        "epocas":       modelo.n_iter_,
        "n_por_classe": n_por_classe,
    }


# ── Carregar modelo ───────────────────────────────────────────────────────────

def carregar_modelo():
    """Carrega o modelo salvo. Retorna None se não existir ou schema desatualizado."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        dados = joblib.load(MODEL_PATH)
    except Exception:
        return None
    if not _CHAVES_OBRIGATORIAS.issubset(dados.keys()):
        return None
    return dados


# ── Predição ──────────────────────────────────────────────────────────────────

def prever(imagem_pil, dados_modelo):
    """Recebe uma imagem PIL e retorna a predição com confiança e top-5."""
    modelo = dados_modelo["modelo"]

    img = imagem_pil.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.flatten().reshape(1, -1)

    probs    = modelo.predict_proba(arr)[0]
    idx_pred = int(np.argmax(probs))
    letra    = TODAS_LETRAS[idx_pred]
    conf     = float(probs[idx_pred]) * 100

    top5_idx = np.argsort(probs)[::-1][:5]
    top5     = [(TODAS_LETRAS[i], round(float(probs[i]) * 100, 1)) for i in top5_idx]

    return {
        "letra":     letra,
        "tipo":      "Maiuscula" if letra.isupper() else "Minuscula",
        "confianca": round(conf, 1),
        "top5":      top5,
    }
