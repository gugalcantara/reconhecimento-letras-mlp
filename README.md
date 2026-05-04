# Reconhecimento de Letras com Redes Neurais

Aplicação web interativa para classificação de letras do alfabeto (maiúsculas e minúsculas) utilizando uma Rede Neural Multicamadas (MLP) treinada com imagens sintéticas geradas localmente.

---

## Grupo

| RA | Nome |
|---|---|
| R0902G8 | GUSTAVO GOMES ALCÂNTARA |
| R093085 | HIGOR FERREIRA CADAMURO |
| F35BGJ0 | IKENNA DANIEL ACHINEFU |
| G03AAI1 | VINICIUS VISCAINO PIRES |
| R059AH4 | YURIE GABRYEL NETTO FRANCISCO |

**Disciplina:** J903 — Inteligência Artificial  
**Professor:** André Marques

---

## Descrição

O projeto implementa um pipeline completo de aprendizado de máquina para reconhecimento óptico de caracteres (OCR), abrangendo desde a geração do conjunto de dados até a interface de predição em tempo real.

O classificador é treinado sobre **10.400 imagens sintéticas** (200 por classe × 52 classes) geradas com variações de escala, rotação, ruído gaussiano e desfoque — técnicas de *data augmentation* que aumentam a robustez do modelo sem necessidade de dados externos.

### Funcionalidades

- Treino de MLP com configuração ajustável (100–400 imagens/classe)
- Predição via upload de imagem ou galeria interativa de letras
- Métricas detalhadas: Accuracy, F1-Score, Recall, Precision (macro e por classe)
- Matriz de Confusão por grupo (maiúsculas / minúsculas)
- Análise de erros com identificação de confusões *cross-group*
- Curva de aprendizado (loss × épocas)
- Relatório completo do `classification_report` do scikit-learn

---

## Tecnologias

| Biblioteca | Finalidade |
|---|---|
| [Streamlit](https://streamlit.io) | Interface web interativa |
| [scikit-learn](https://scikit-learn.org) | MLP (`MLPClassifier`) e métricas |
| [Pillow (PIL)](https://pillow.readthedocs.io) | Geração e processamento de imagens |
| [NumPy](https://numpy.org) | Operações matriciais |
| [pandas](https://pandas.pydata.org) | Tabulação de resultados |
| [matplotlib](https://matplotlib.org) | Visualização de gráficos |
| [joblib](https://joblib.readthedocs.io) | Serialização do modelo treinado |

**Python:** 3.10 ou superior

---

## Arquitetura do Modelo

```
Entrada: imagem 28×28 pixels (784 atributos)
         ↓
Camada oculta 1: 512 neurônios (ReLU)
         ↓
Camada oculta 2: 256 neurônios (ReLU)
         ↓
Camada oculta 3: 128 neurônios (ReLU)
         ↓
Saída: 52 classes (softmax) — A-Z e a-z
```

**Configurações de treino:**
- Otimizador: Adam (`learning_rate_init=0.001`)
- Critério de parada antecipada: 20 épocas sem melhoria
- Validação interna: 10% dos dados de treino
- Divisão treino/teste: 80% / 20% (estratificada)

---

## Pipeline de Execução

O projeto segue uma sequência linear de blocos, do dado bruto até a predição final:

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. gerar_dataset(n_por_classe)                                  │
│    Gera n × 52 imagens sintéticas com variações aleatórias.     │
│    Saída: X  shape (N, 784) · y shape (N,) — índices 0–51       │
└────────────────────────┬────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. train_test_split(X, y, test_size=0.20, stratify=y)           │
│    Divide os dados mantendo proporção igual de cada classe.      │
│    Saída: X_train, X_test, y_train, y_test                      │
└────────────────────────┬────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. MLPClassifier.fit(X_train, y_train)                          │
│    Treina a rede com Adam. Usa 10% de X_train como validação     │
│    interna e para antecipadamente se não houver melhora em 20    │
│    épocas (early stopping).                                      │
└────────────────────────┬────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. modelo.predict(X_test)                                        │
│    Aplica o modelo treinado nos dados de teste.                  │
│    Saída: y_pred — vetor de classes previstas                    │
└────────────────────────┬────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. accuracy_score / f1_score / recall_score / precision_score   │
│    Calcula todas as métricas comparando y_test × y_pred.        │
└────────────────────────┬────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│ 6. joblib.dump(...)                                              │
│    Serializa modelo + métricas + curva de loss em               │
│    models/modelo_letras.joblib para uso na aplicação.           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Estrutura do Projeto

```
Desafio - IA/
├── app.py                  # Entry point — interface Streamlit
├── modelo.py               # Shim de compatibilidade (re-exporta src/modelo.py)
├── src/
│   ├── __init__.py
│   └── modelo.py           # Lógica de geração de dados, treino e predição
├── models/                 # Artefatos gerados em runtime (ignorados pelo git)
│   └── modelo_letras.joblib
├── requirements.txt        # Dependências Python
├── .gitignore
└── README.md
```

---

## Como Executar

### 1. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd "Desafio - IA"
```

### 2. Criar ambiente virtual (recomendado)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Executar a aplicação

```bash
streamlit run app.py
```

A aplicação abrirá automaticamente no navegador em `http://localhost:8501`.

### 5. Treinar o modelo

Na primeira execução, nenhum modelo estará disponível. No painel lateral:

1. Ajuste a quantidade de **imagens por classe** (padrão: 200)
2. Clique em **"Treinar agora"**
3. Aguarde a conclusão (tipicamente 2–5 minutos)

---

## Métricas de Avaliação

Todas as métricas são calculadas sobre o **conjunto de teste** — dados nunca vistos durante o treino.

| Métrica | Descrição |
|---|---|
| **Accuracy** | Proporção de predições corretas no total |
| **Precision** | Dos exemplos previstos como classe X, quantos realmente eram X? |
| **Recall** | De todos os exemplos reais da classe X, quantos foram encontrados? |
| **F1-Score** | Média harmônica entre Precision e Recall |
| **Macro** | Média simples entre as 52 classes (peso igual para todas) |

### Resultados Típicos

Com 200 imagens por classe (~10.400 imagens no total):

| Métrica | Valor aproximado |
|---|---|
| Accuracy | 85–92% |
| F1-Score (macro) | 84–91% |
| Recall (macro) | 84–91% |

> Os valores variam conforme a quantidade de imagens e as condições de geração.

### Curva de Aprendizado

Além das métricas pontuais, a aplicação exibe a **curva de loss** ao longo das épocas de treino (aba *Relatório*). Ela mostra como o erro cross-entropy decresce a cada época e onde o early stopping interrompeu o treino.

```
Loss
 │\
 │ \
 │  \──
 │     \───────
 │             \──────────── (early stop aqui)
 └──────────────────────────── Épocas
```

- **Queda íngreme no início:** a rede ajusta rapidamente os pesos nas primeiras épocas
- **Plateau:** convergência — ganhos marginais por época se tornam pequenos
- **Parada antecipada:** interrompe antes de overfitting, economizando tempo

---

## Geração de Dados Sintéticos

Por não utilizar datasets externos, o projeto gera as imagens localmente com técnicas de *data augmentation*:

- **Escala variável:** fonte com tamanho entre 52–80% da imagem
- **Deslocamento aleatório:** translação de até ±3 pixels
- **Rotação:** ângulo entre −14° e +14°
- **Ruído gaussiano:** desvio padrão de 14 em escala 0–255
- **Desfoque (GaussianBlur):** aplicado aleatoriamente em 35% das amostras

Isso simula variações de escrita e captura presentes em cenários reais, sem a necessidade de coleta manual de dados.

---

## Lógica de Predição

Quando o usuário envia uma imagem ou clica em uma letra na galeria, o seguinte fluxo é executado:

```
Imagem de entrada (qualquer tamanho, RGB ou escala de cinza)
         ↓
convert("L")          → converte para escala de cinza (1 canal)
         ↓
resize(28×28)         → redimensiona para o tamanho esperado pela rede
         ↓
flatten()             → transforma a matriz 28×28 em vetor de 784 valores
         ↓
/ 255.0               → normaliza para o intervalo [0.0, 1.0]
         ↓
predict_proba()       → rede retorna vetor de 52 probabilidades (softmax)
         ↓
argmax(probs)         → índice da maior probabilidade = classe prevista
         ↓
TODAS_LETRAS[idx]     → converte índice (0–51) para a letra correspondente
         ↓
top5 = argsort()[-5:] → as 5 letras mais prováveis com suas probabilidades
```

O valor da maior probabilidade é exibido como **confiança** (em %):

| Confiança | Cor de exibição | Interpretação |
|---|---|---|
| ≥ 70% | Amarelo | Predição segura |
| 40–69% | Laranja | Predição moderada |
| < 40% | Vermelho | Predição incerta |

---

## Referências

- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3ª ed.). O'Reilly Media.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- LeCun, Y., Cortes, C., & Burges, C. J. C. (1998). The MNIST database of handwritten digits.
- Documentação oficial do [scikit-learn — MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
