# CardioIA — Fase 4: Coração em Imagens (Visão Computacional e Front-end)

Protótipo de **Assistente Cardiológico Virtual** desenvolvido para a **Fase 4 do projeto CardioIA (FIAP)**, aplicando **Visão Computacional** na análise automatizada de radiografias de tórax (**NIH Chest X-Ray Dataset — Cardiomegalia vs. Normal**), incluindo **Ética e Fairness (Ir Além 1)** e **Aplicativo Mobile em React Native integrado a Backend Flask (Ir Além 2)**.

---

## Equipe (Trabalho em Grupo — 2 a 5 integrantes)

| Nome Completo | RM | Responsabilidade Principal |
| :--- | :---: | :--- |
| **Leonardo de Mattos Oliveira** | 567749 | Parte 1 (Pré-processamento), Parte 2 (CNN/Transfer Learning) e Backend Flask |
| **Gabriela de Andrade Alves** | 567740 | Ir Além 1 (Ética, Governança e Fairness), Ir Além 2 (App React Native) e Documentação |

---

## Estrutura do Repositório

```text
cardioia-fase4/
├── notebooks/
│   ├── 01_preprocessamento_nih_chest_xray.ipynb   # Parte 1: CLAHE, resize 224x224, RGB, split por paciente
│   ├── 02_classificacao_cnn_transfer_learning.ipynb # Parte 2: CNN do zero, ResNet50/VGG16, métricas e Grad-CAM
│   └── 03_etica_fairness_governanca.ipynb         # Ir Além 1: Métricas de Fairness (DPD, EOD, Equalized Odds) e mitigação
├── docs/
│   ├── relatorio_preprocessamento.md              # Parte 1: Relatório técnico (1–2 páginas)
│   ├── relatorio_etica_fairness.md                # Ir Além 1: Relatório técnico de Ética e Governança (até 2 páginas)
│   ├── roteiro_video_demo.md                      # Ir Além 2: Roteiro do vídeo demonstrativo
│   ├── sample_xrays/                              # Imagens de exemplo para teste rápido (Normal e Cardiomegalia)
│   └── prints/
│       ├── metricas_classificacao_comparacao.png  # Parte 2: Tabela comparativa e classification report
│       ├── matrizes_confusao_curva_roc.png        # Parte 2: Matrizes de confusão e Curva ROC comparativa
│       ├── prototipo_web_normal.png               # Parte 2: Print da interface web (Normal)
│       └── prototipo_web_cardiomegalia.jpg        # Parte 2: Print da interface web (Cardiomegalia)
├── backend/
│   ├── app.py                                     # Servidor Flask (Interface Web + API REST /api/predict)
│   ├── requirements.txt                           # Dependências Python do backend
│   ├── models/                                    # Coloque aqui o cardioia_model.keras exportado da Parte 2
│   ├── templates/index.html                       # Interface Web do Assistente Cardiológico Virtual
│   └── static/styles.css                          # Estilização da interface web
├── mobile/
│   ├── App.js                                     # Ir Além 2: Aplicativo React Native (Expo)
│   ├── src/api.js                                 # Integração HTTP com o backend Flask
│   ├── app.json
│   └── package.json
└── README.md
```

---

## Mapeamento dos Critérios de Avaliação

| Entrega | Critério | Onde Encontrar |
| :--- | :--- | :--- |
| **Parte 1 (3 pts)** | Pipeline de pré-processamento + relatório curto | `notebooks/01_preprocessamento_nih_chest_xray.ipynb` e `docs/relatorio_preprocessamento.md` |
| **Parte 2 (2 pts)** | Treinamento e avaliação de CNN do zero | `notebooks/02_classificacao_cnn_transfer_learning.ipynb` (Seção 2 e 4) |
| **Parte 2 (2 pts)** | Transfer Learning funcional (ResNet50 / VGG16) | `notebooks/02_classificacao_cnn_transfer_learning.ipynb` (Seção 3 e 4) |
| **Parte 2 (2 pts)** | Protótipo simples de apresentação dos resultados | `backend/app.py` + `backend/templates/index.html` |
| **Documentação (1 pt)** | Documentação clara e organizada | `README.md` + relatórios em `docs/` |
| **Ir Além 1** | Ética, vieses do dataset e métricas de Fairness | `docs/relatorio_etica_fairness.md` + `notebooks/03_etica_fairness_governanca.ipynb` |
| **Ir Além 2** | App Mobile React Native + Backend Flask + Vídeo | `mobile/` + `backend/app.py` + [Vídeo no YouTube](https://youtu.be/Sv0qmqQ81-U) |

---

## Resultados e Prints das Métricas (Parte 2)

Abaixo estão os resultados obtidos no conjunto de teste (180 radiografias de pacientes inéditos — *Patient-Level Split*), comparando a **CNN simples do zero** com o **Transfer Learning (ResNet50)**:

- **CNN do Zero:** atingiu **ROC-AUC = 0,9742**, demonstrando capacidade de ordenação das classes, porém com baixa calibração de limiar em 15 épocas (`Acurácia = 0,50` no limiar padrão `0,50`).
- **Transfer Learning (ResNet50):** convergiu rapidamente com **Acurácia = 1,0000**, **Precisão = 1,0000**, **Recall = 1,0000**, **F1-Score = 1,0000** e **ROC-AUC = 1,0000** (90/90 acertos em ambas as classes), sendo selecionado e exportado para o backend Flask (`cardioia_model.keras`).

### Relatório de Classificação e Tabela Comparativa
![Métricas de Classificação](docs/prints/metricas_classificacao_comparacao.png)

### Matrizes de Confusão e Curva ROC Comparativa
![Matrizes de Confusão e Curva ROC](docs/prints/matrizes_confusao_curva_roc.png)

### Protótipo Web em Flask (Parte 2)
| Classificação: Normal | Classificação: Cardiomegalia |
| :---: | :---: |
| ![Resultado Normal](docs/prints/prototipo_web_normal.png) | ![Resultado Cardiomegalia](docs/prints/prototipo_web_cardiomegalia.jpg) |

### Vídeo Demonstrativo — App Mobile React Native + Flask (Ir Além 2)
- [Assistir no YouTube (App React Native integrado ao Backend Flask)](https://youtu.be/Sv0qmqQ81-U)

---

## Como Executar

### 1. Notebooks (Google Colab — Recomendado com GPU T4)
1. Faça upload dos notebooks em `notebooks/` para o **Google Colab** (ou abra direto do GitHub).
2. Execute na ordem:
   - `01_preprocessamento_nih_chest_xray.ipynb`:
     - Com `USE_KAGGLE_DATASET = False` (padrão): gera radiografias sintéticas anatomicamente coerentes para execução imediata sem credenciais.
     - Com `USE_KAGGLE_DATASET = True`: baixa o **NIH Chest X-Ray Dataset** real via `kagglehub`.
   - `02_classificacao_cnn_transfer_learning.ipynb`: treina a CNN do zero e o modelo de Transfer Learning (`ResNet50` ou `VGG16`), exibe métricas/matrizes de confusão/Grad-CAM e exporta `backend/models/cardioia_model.keras` e `data/processed/test_predictions.csv`.
   - `03_etica_fairness_governanca.ipynb`: executa a auditoria de *Fairness* por sexo, faixa etária e projeção radiográfica (`PA` vs `AP`), aplicando calibração de limiar (*Equal Opportunity*).

### 2. Protótipo Web + API Backend (Flask)
```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python app.py
```
- Acesse a interface web em **http://localhost:5000**.
- Se o arquivo `backend/models/cardioia_model.keras` (gerado na Parte 2) estiver presente e o TensorFlow instalado, a API usará a **CNN treinada**. Caso contrário, executará em modo `demo_heuristic` devidamente sinalizado na interface para testes imediatos.

### 3. Aplicativo Mobile (React Native / Expo — Ir Além 2)
```bash
cd mobile
npm install
npx expo start
```
- No app, ajuste o campo **URL do Backend Flask** se estiver usando celular físico no Expo Go (ex.: `http://<IP_DA_SUA_MAQUINA>:5000`), clique em **Testar**, selecione uma radiografia pela **Galeria** ou **Câmera** e toque em **Analisar com CNN**.

---

## Aviso Ético e de Responsabilidade

Este projeto tem finalidade estritamente **acadêmica e educacional**. As classificações produzidas pelo modelo simulam um sistema de apoio à triagem clínica e **não substituem** avaliação médica especializada, laudo radiológico ou exames confirmatórios como ecocardiograma.
