"""
app.py — Reconhecimento de Letras
Rodar: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix as cm_fn

from src.modelo import (
    TODAS_LETRAS, LETRAS_MAIUSCULAS, LETRAS_MINUSCULAS,
    treinar, carregar_modelo, prever, gerar_imagem,
)

# ── Configuração da página ────────────────────────────────────────────────────

st.set_page_config(
    page_title="Reconhecimento de Letras",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

/* Remove botão de screenshot e toolbar do Streamlit */
[data-testid="stToolbar"]    { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
#MainMenu                    { visibility: hidden !important; }
footer                       { visibility: hidden !important; }

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; letter-spacing: -1px; }

.resultado-box {
    background: #0f0f0f;
    border: 2px solid #e8ff3a;
    border-radius: 12px;
    padding: 28px 32px;
    text-align: center;
    margin: 16px 0;
}
.letra-grande {
    font-family: 'Space Mono', monospace;
    font-size: 96px;
    font-weight: 700;
    color: #e8ff3a;
    line-height: 1;
    margin: 0;
}
.tipo-badge {
    display: inline-block;
    background: #1a1a1a;
    border: 1px solid #444;
    border-radius: 20px;
    padding: 4px 16px;
    font-size: 13px;
    color: #aaa;
    margin-top: 8px;
    font-family: 'Space Mono', monospace;
}
.conf-label {
    font-size: 11px;
    color: #666;
    margin-top: 16px;
    text-transform: uppercase;
    letter-spacing: 2px;
}
.conf-valor {
    font-family: 'Space Mono', monospace;
    font-size: 36px;
    font-weight: 700;
}
.metric-card {
    background: #111;
    border: 1px solid #222;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.metric-label {
    font-size: 11px;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 20px;
    color: #e8ff3a;
    font-weight: 700;
}
.big-metric {
    background: #0f0f0f;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}
.big-metric-label {
    font-size: 11px;
    color: #666;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 6px;
}
.big-metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 42px;
    font-weight: 700;
    color: #e8ff3a;
}
.big-metric-sub {
    font-size: 12px;
    color: #555;
    margin-top: 4px;
}
.instrucao {
    background: #111;
    border-left: 3px solid #e8ff3a;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    font-size: 14px;
    color: #ccc;
    margin-bottom: 16px;
}
.stButton > button {
    background: #e8ff3a !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
}
.stButton > button:hover {
    background: #fff !important;
}
</style>
""", unsafe_allow_html=True)

# ── Estado da sessão ──────────────────────────────────────────────────────────

for chave in ("dados_modelo", "resultado", "img_galeria"):
    if chave not in st.session_state:
        st.session_state[chave] = None

# ── Funções de visualização ───────────────────────────────────────────────────

def exibir_resultado(res):
    conf = res["confianca"]
    cor  = "#e8ff3a" if conf >= 70 else "#ff9f43" if conf >= 40 else "#ff6b6b"

    st.markdown(f"""
    <div class="resultado-box">
        <p class="letra-grande">{res['letra']}</p>
        <span class="tipo-badge">{res['tipo']}</span>
        <p class="conf-label">Confianca</p>
        <p class="conf-valor" style="color:{cor}">{conf:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

    letras_top = [f"'{l}'" for l, _ in res["top5"]]
    probs_top  = [p for _, p in res["top5"]]
    cores      = ["#e8ff3a"] + ["#333"] * 4

    fig, ax = plt.subplots(figsize=(5, 2.6))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0f0f0f")
    ax.barh(letras_top[::-1], probs_top[::-1],
            color=cores[::-1], edgecolor="none", height=0.55)
    for i, val in enumerate(probs_top[::-1]):
        ax.text(val + 0.3, i, f"{val:.1f}%", va="center", color="#999", fontsize=9)
    ax.set_xlim(0, max(probs_top[0] * 1.3, 2.0))
    ax.spines[:].set_visible(False)
    ax.xaxis.set_visible(False)
    ax.tick_params(colors="#aaa", labelsize=10)
    for label in ax.get_yticklabels():
        label.set_color("#e8ff3a" if label.get_text() == f"'{res['letra']}'" else "#777")
        label.set_fontfamily("monospace")
    plt.tight_layout(pad=0.4)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def grafico_metricas_por_classe(dados):
    f1s  = np.array(dados["f1_por_classe"])
    rec  = np.array(dados["recall_por_classe"])
    pre  = np.array(dados["prec_por_classe"])

    fig, axes = plt.subplots(3, 1, figsize=(22, 12))
    fig.patch.set_facecolor("#0a0a0a")

    configs = [
        (f1s, "F1-Score por Classe",  "#e8ff3a"),
        (rec, "Recall por Classe",    "#4ecdc4"),
        (pre, "Precision por Classe", "#ff6b9d"),
    ]

    for ax, (vals, titulo, cor) in zip(axes, configs):
        ax.set_facecolor("#0a0a0a")
        cores_b = [cor if v >= 0.75 else "#555" if v >= 0.50 else "#2a2a2a" for v in vals]
        ax.bar(TODAS_LETRAS, vals, color=cores_b, edgecolor="none", width=0.7)
        ax.axhline(np.mean(vals), color="#fff", linewidth=1, linestyle="--",
                   alpha=0.4, label=f"Media: {np.mean(vals):.3f}")
        ax.set_ylim(0, 1.12)
        ax.set_title(titulo, color="#ccc", fontsize=11, pad=6)
        ax.tick_params(colors="#666", labelsize=8)
        ax.spines[:].set_color("#222")
        ax.legend(fontsize=9, labelcolor="#aaa", facecolor="#111", edgecolor="#333")
        ax.axvline(25.5, color="#e8ff3a", linewidth=1, alpha=0.4, linestyle=":")
        for i, v in enumerate(vals):
            if v < 0.50:
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center",
                        fontsize=6, color="#ff6b6b", rotation=90)

    axes[0].text(13, 1.06, "MAIUSCULAS", ha="center", color="#e8ff3a", fontsize=8, alpha=0.7)
    axes[0].text(39, 1.06, "minusculas", ha="center", color="#e8ff3a", fontsize=8, alpha=0.7)

    plt.tight_layout(pad=1.5)
    return fig


def grafico_matriz(dados, grupo):
    y_t = np.array(dados["y_test"])
    y_p = np.array(dados["y_pred"])

    if grupo == "maiusculas":
        mask  = y_t < 26
        sub_t = y_t[mask]
        sub_p = np.where(y_p[mask] < 26, y_p[mask], 99)
        ok    = sub_p < 26
        labels = LETRAS_MAIUSCULAS
        cmap   = "YlOrRd"
        titulo = "Matriz de Confusao — MAIUSCULAS (A-Z)"
    else:
        mask  = y_t >= 26
        sub_t = y_t[mask] - 26
        sub_p = np.where(y_p[mask] >= 26, y_p[mask] - 26, 99)
        ok    = sub_p < 26
        labels = LETRAS_MINUSCULAS
        cmap   = "GnBu"
        titulo = "Matriz de Confusao — minusculas (a-z)"

    cm = cm_fn(sub_t[ok], sub_p[ok], labels=list(range(26)))

    fig, ax = plt.subplots(figsize=(14, 12))
    fig.patch.set_facecolor("#0a0a0a")
    ax.set_facecolor("#0a0a0a")
    im = ax.imshow(cm, cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.set_xticks(range(26))
    ax.set_yticks(range(26))
    ax.set_xticklabels(labels, fontsize=9, color="#aaa")
    ax.set_yticklabels(labels, fontsize=9, color="#aaa")
    ax.set_xlabel("Letra prevista pelo modelo", color="#aaa", fontsize=11, labelpad=10)
    ax.set_ylabel("Letra real",                 color="#aaa", fontsize=11, labelpad=10)
    ax.set_title(titulo, color="#eee", fontsize=13, pad=14, fontweight="bold")

    for i in range(26):
        for j in range(26):
            val = cm[i, j]
            if val > 0:
                cor_txt = "white" if val < cm.max() * 0.6 else "black"
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=7, color=cor_txt)

    ax.spines[:].set_color("#333")
    plt.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Modelo")

    # Carrega modelo salvo se ainda não está na sessão
    if st.session_state.dados_modelo is None:
        with st.spinner("Carregando modelo salvo..."):
            dados_disco = carregar_modelo()
        if dados_disco:
            st.session_state.dados_modelo = dados_disco

    dados = st.session_state.dados_modelo

    if dados:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{dados['acc_teste'] * 100:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">F1-Score (macro)</div>
            <div class="metric-value">{dados['f1_macro'] * 100:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Recall (macro)</div>
            <div class="metric-value">{dados['recall_macro'] * 100:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Epocas de treino</div>
            <div class="metric-value">{dados['epocas']}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Imagens por classe</div>
            <div class="metric-value">{dados['n_por_classe']}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Nenhum modelo encontrado. Treine abaixo.")

    st.markdown("---")
    st.markdown("**Treinar modelo**")

    n_amostras = st.slider(
        "Imagens por classe", 100, 400, 200, 50,
        help="Mais imagens = melhor accuracy, mais tempo de treino."
    )
    st.caption(f"Total: {52 * n_amostras:,} imagens — 52 classes")

    if st.button("Treinar agora", use_container_width=True):
        barra  = st.progress(0, text="Iniciando...")
        status = st.empty()

        def cb(idx, total):
            barra.progress(
                idx / total,
                text=f"[1/2] Gerando imagens — '{TODAS_LETRAS[idx - 1]}' ({idx}/{total})"
            )

        def fase_cb(msg):
            barra.progress(1.0, text=f"[2/2] {msg}")

        try:
            metricas = treinar(n_por_classe=n_amostras, callback=cb, fase_callback=fase_cb)
            barra.empty()
            status.success(
                f"Concluido — Accuracy: {metricas['acc_teste']*100:.1f}% · "
                f"F1: {metricas['f1_macro']*100:.1f}% · "
                f"Recall: {metricas['recall_macro']*100:.1f}%"
            )
            with st.spinner("Carregando modelo treinado..."):
                st.session_state.dados_modelo = carregar_modelo()
            st.rerun()
        except Exception as exc:
            barra.empty()
            status.error(f"Erro durante o treino: {exc}")

    st.markdown("---")
    st.caption(
        "Rede neural treinada com imagens sinteticas de letras. "
        "52 classes: A-Z maiusculas e a-z minusculas."
    )

# ── Cabecalho ─────────────────────────────────────────────────────────────────

st.markdown("# Reconhecimento de Letras")
st.markdown(
    "Rede neural que identifica letras **maiusculas** e **minusculas** — 52 classes no total."
)

if not st.session_state.dados_modelo:
    st.markdown("""
    <div style="
        background:#111;border:1px solid #2a2a2a;border-radius:14px;
        padding:36px 40px;margin:24px 0 32px;
    ">
        <h2 style="font-family:'Space Mono',monospace;color:#e8ff3a;margin:0 0 14px;font-size:22px;">
            Nenhum modelo encontrado
        </h2>
        <p style="color:#aaa;font-size:15px;line-height:1.7;margin:0;">
            Esta aplicação usa uma <strong style="color:#fff">rede neural MLP</strong>
            para reconhecer <strong style="color:#fff">52 classes de letras</strong>
            (A–Z maiúsculas + a–z minúsculas).<br>
            O modelo é gerado localmente com imagens sintéticas — sem downloads externos.<br><br>
            Ajuste a quantidade de imagens abaixo e clique em <strong style="color:#e8ff3a">Treinar agora</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    _, col_c, _ = st.columns([1, 2, 1])
    with col_c:
        n_home = st.slider(
            "Imagens por classe", 100, 400, 200, 50,
            key="n_home",
            help="Mais imagens = melhor accuracy, mais tempo de treino.",
        )
        st.caption(f"Total: {52 * n_home:,} imagens · 52 classes · estimativa: {n_home // 40}–{n_home // 25} min")

        if st.button("Treinar agora", use_container_width=True, key="btn_home"):
            barra  = st.progress(0, text="Iniciando...")
            status = st.empty()

            def cb_h(idx, total):
                barra.progress(
                    idx / total,
                    text=f"[1/2] Gerando imagens — '{TODAS_LETRAS[idx - 1]}' ({idx}/{total})",
                )

            def fase_cb_h(msg):
                barra.progress(1.0, text=f"[2/2] {msg}")

            try:
                metricas = treinar(n_por_classe=n_home, callback=cb_h, fase_callback=fase_cb_h)
                barra.empty()
                status.success(
                    f"Concluido — Accuracy: {metricas['acc_teste']*100:.1f}% · "
                    f"F1: {metricas['f1_macro']*100:.1f}% · "
                    f"Recall: {metricas['recall_macro']*100:.1f}%"
                )
                with st.spinner("Carregando modelo treinado..."):
                    st.session_state.dados_modelo = carregar_modelo()
                st.rerun()
            except Exception as exc:
                barra.empty()
                status.error(f"Erro durante o treino: {exc}")

    st.stop()

dados = st.session_state.dados_modelo

# ── Abas ──────────────────────────────────────────────────────────────────────

tab_upload, tab_galeria, tab_metricas, tab_confusao, tab_relatorio = st.tabs([
    "Upload de imagem",
    "Galeria de letras",
    "Metricas",
    "Matriz de Confusao",
    "Relatorio",
])

# ── Upload ────────────────────────────────────────────────────────────────────

with tab_upload:
    col_e, col_d = st.columns([1, 1], gap="large")

    with col_e:
        st.markdown("""
        <div class="instrucao">
        Envie uma imagem com uma unica letra.
        Funciona melhor com letra escura em fundo claro.
        </div>
        """, unsafe_allow_html=True)

        arquivo = st.file_uploader(
            "Imagem",
            type=["png", "jpg", "jpeg", "bmp"],
            label_visibility="collapsed",
        )

        if arquivo:
            img_pil = Image.open(arquivo)
            st.image(img_pil, caption="Imagem enviada", use_container_width=True)

            if st.button("Identificar letra", use_container_width=True):
                with st.spinner("Analisando..."):
                    st.session_state.resultado = prever(img_pil, dados)

    with col_d:
        if st.session_state.resultado:
            exibir_resultado(st.session_state.resultado)

# ── Galeria ───────────────────────────────────────────────────────────────────

with tab_galeria:
    st.markdown("""
    <div class="instrucao">
    Clique em qualquer letra para gerar uma amostra sintetica
    e ver o modelo identificar em tempo real.
    Cada clique gera uma variacao diferente da mesma letra.
    </div>
    """, unsafe_allow_html=True)

    col_g, col_r = st.columns([2, 1], gap="large")

    with col_g:
        st.markdown("**A - Z (maiusculas)**")
        cols_mai = st.columns(13)
        for i, letra in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            with cols_mai[i % 13]:
                if st.button(letra, key=f"MAI_{letra}"):
                    img = gerar_imagem(letra, variacao=True)
                    st.session_state.resultado   = prever(Image.fromarray(img), dados)
                    st.session_state.img_galeria = img

        st.markdown("**a - z (minusculas)**")
        cols_min = st.columns(13)
        for i, letra in enumerate("abcdefghijklmnopqrstuvwxyz"):
            with cols_min[i % 13]:
                if st.button(letra, key=f"MIN_{letra}"):
                    img = gerar_imagem(letra, variacao=True)
                    st.session_state.resultado   = prever(Image.fromarray(img), dados)
                    st.session_state.img_galeria = img

    with col_r:
        if st.session_state.img_galeria is not None:
            st.image(
                st.session_state.img_galeria,
                caption="Amostra gerada",
                width=150,
            )
        if st.session_state.resultado:
            exibir_resultado(st.session_state.resultado)

# ── Metricas ──────────────────────────────────────────────────────────────────

with tab_metricas:
    st.markdown("### Desempenho do Modelo")
    st.markdown("""
    <div class="instrucao">
    Todas as metricas sao calculadas sobre o conjunto de <strong>teste</strong> —
    dados que o modelo nunca viu durante o treino.
    Isso garante uma avaliacao honesta da capacidade de generalizacao.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="big-metric">
            <div class="big-metric-label">Accuracy</div>
            <div class="big-metric-value">{dados['acc_teste']*100:.1f}%</div>
            <div class="big-metric-sub">% de acertos no total</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="big-metric">
            <div class="big-metric-label">F1-Score</div>
            <div class="big-metric-value">{dados['f1_macro']*100:.1f}%</div>
            <div class="big-metric-sub">Macro — equilibrio P x R</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="big-metric">
            <div class="big-metric-label">Recall</div>
            <div class="big-metric-value">{dados['recall_macro']*100:.1f}%</div>
            <div class="big-metric-sub">Macro — cobertura real</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="big-metric">
            <div class="big-metric-label">Precision</div>
            <div class="big-metric-value">{dados['precision_macro']*100:.1f}%</div>
            <div class="big-metric-sub">Macro — valor preditivo</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    with st.expander("O que cada metrica significa?"):
        st.markdown("""
**Accuracy:** porcentagem de previsoes corretas no total.
Intuitiva, mas pode enganar com classes desbalanceadas.

**Precision:** dos casos previstos como classe X, quantos realmente eram X?
- Precision alta = poucos falsos positivos
- Falso positivo: o modelo disse que era 'A', mas era outra letra

**Recall:** de todos os casos reais da classe X, quantos o modelo encontrou?
- Recall alto = poucos falsos negativos
- Falso negativo: o modelo nao reconheceu um 'A' que era de fato 'A'

**F1-Score:** media harmonica entre Precision e Recall.
Equilibra os dois — util quando nao se pode sacrificar um pelo outro.
Formula: `F1 = 2 x (Precision x Recall) / (Precision + Recall)`

**Macro:** calcula a metrica por classe e tira a media simples (todas as classes com mesmo peso).
**Weighted:** pondera cada classe pela quantidade de exemplos reais.
        """)

    st.markdown("### F1 · Recall · Precision por Classe")
    st.caption(
        "Amarelo = bom (>=0.75)  |  Cinza = regular  |  Escuro = dificil (<0.50)  |  "
        "Linha pontilhada = divisao maiusculas / minusculas"
    )

    fig_metricas = grafico_metricas_por_classe(dados)
    st.pyplot(fig_metricas, use_container_width=True)
    plt.close(fig_metricas)

    st.markdown("### Classes com melhor e pior desempenho")

    f1s   = np.array(dados["f1_por_classe"])
    recs  = np.array(dados["recall_por_classe"])
    precs = np.array(dados["prec_por_classe"])

    df_cls = pd.DataFrame({
        "Letra":     TODAS_LETRAS,
        "Tipo":      ["Maiuscula" if l.isupper() else "Minuscula" for l in TODAS_LETRAS],
        "Precision": np.round(precs, 3),
        "Recall":    np.round(recs,  3),
        "F1-Score":  np.round(f1s,   3),
    })

    col_p, col_m = st.columns(2)
    with col_p:
        st.markdown("**10 piores F1-Score**")
        st.dataframe(
            df_cls.sort_values("F1-Score").head(10),
            use_container_width=True,
            hide_index=True,
        )
    with col_m:
        st.markdown("**10 melhores F1-Score**")
        st.dataframe(
            df_cls.sort_values("F1-Score", ascending=False).head(10),
            use_container_width=True,
            hide_index=True,
        )

# ── Matriz de Confusao ────────────────────────────────────────────────────────

with tab_confusao:
    st.markdown("### Matriz de Confusao")
    st.markdown("""
    <div class="instrucao">
    <strong>Como ler:</strong>
    Linha = letra real · Coluna = letra prevista pelo modelo ·
    Diagonal principal = acertos · Fora da diagonal = erros especificos.<br>
    Exemplo: celula (linha B, coluna D) com valor 3 significa que
    3 imagens reais da letra 'B' foram classificadas como 'D'.
    </div>
    """, unsafe_allow_html=True)

    grupo_sel = st.radio(
        "Grupo:",
        ["Maiusculas (A-Z)", "Minusculas (a-z)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    grupo = "maiusculas" if "Maiusculas" in grupo_sel else "minusculas"

    fig_cm = grafico_matriz(dados, grupo)
    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)

    st.markdown("### Erros mais frequentes")

    y_t = np.array(dados["y_test"])
    y_p = np.array(dados["y_pred"])

    erros = []
    for real in range(52):
        for prev in range(52):
            if real != prev:
                n = int(np.sum((y_t == real) & (y_p == prev)))
                if n > 0:
                    erros.append({
                        "Real":       TODAS_LETRAS[real],
                        "Previsto":   TODAS_LETRAS[prev],
                        "Tipo Real":  "MAIUSC" if real < 26 else "minusc",
                        "Tipo Prev":  "MAIUSC" if prev < 26 else "minusc",
                        "Casos":      n,
                        "Cross-group": (real % 26 == prev % 26),
                    })

    if not erros:
        st.success("Nenhum erro encontrado — o modelo classificou todas as letras corretamente.")
    else:
        df_erros = pd.DataFrame(erros).sort_values("Casos", ascending=False)
        st.dataframe(df_erros.head(20), use_container_width=True, hide_index=True)

        total = int(df_erros["Casos"].sum())
        cross = int(df_erros[df_erros["Cross-group"]]["Casos"].sum())
        st.caption(
            f"Total de erros: {total}  |  "
            f"Cross-group (mesma letra, caixa trocada): {cross} ({cross/max(total,1)*100:.1f}%)  |  "
            f"Letra diferente: {total - cross} ({(total - cross)/max(total,1)*100:.1f}%)"
        )

# ── Relatorio ─────────────────────────────────────────────────────────────────

with tab_relatorio:
    st.markdown("### Relatorio de Classificacao")
    st.markdown("""
    <div class="instrucao">
    Saida completa do <code>classification_report</code> do scikit-learn,
    conforme apresentado no Notebook 2 da aula.
    Support = quantidade real de exemplos de cada classe no conjunto de teste.
    </div>
    """, unsafe_allow_html=True)

    st.code(dados.get("relatorio_txt", "Relatorio nao disponivel."), language="text")

    loss_curve = dados.get("loss_curve", [])
    if loss_curve:
        st.markdown("### Curva de Aprendizado")
        st.caption(
            "Mostra como o erro (loss) diminuiu ao longo das epocas. "
            "Escala logaritmica para melhor visualizacao da convergencia."
        )

        fig_lc, ax = plt.subplots(figsize=(10, 4))
        fig_lc.patch.set_facecolor("#0a0a0a")
        ax.set_facecolor("#0a0a0a")

        ax.plot(range(1, len(loss_curve) + 1), loss_curve,
                color="#e8ff3a", linewidth=2, label="Loss de treino")
        ax.set_yscale("log")
        ax.set_xlabel("Epoca", color="#aaa", fontsize=11)
        ax.set_ylabel("Cross-Entropy Loss (escala log)", color="#aaa", fontsize=11)
        ax.set_title("Curva de Aprendizado", color="#eee", fontsize=13)
        ax.tick_params(colors="#555")
        ax.spines[:].set_color("#222")
        ax.legend(fontsize=10, labelcolor="#aaa", facecolor="#111", edgecolor="#333")

        ax.annotate(
            f"Final: {loss_curve[-1]:.4f}",
            xy=(len(loss_curve), loss_curve[-1]),
            xytext=(-80, 20),
            textcoords="offset points",
            color="#e8ff3a",
            fontsize=10,
            arrowprops=dict(arrowstyle="->", color="#e8ff3a", lw=1.2),
        )

        plt.tight_layout()
        st.pyplot(fig_lc, use_container_width=True)
        plt.close(fig_lc)

        reducao = (1 - loss_curve[-1] / loss_curve[0]) * 100
        st.caption(
            f"Loss inicial: {loss_curve[0]:.4f}  ->  "
            f"Loss final: {loss_curve[-1]:.4f}  |  "
            f"Reducao: {reducao:.1f}% em {len(loss_curve)} epocas"
        )
