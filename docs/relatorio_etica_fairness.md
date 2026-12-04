# Relatório Técnico — Ir Além 1: Ética, Governança e *Fairness* em Visão Computacional na Saúde

**Projeto:** CardioIA — Fase 4 (Coração em Imagens)  
**Dataset Avaliado:** NIH Chest X-Ray Dataset (*Cardiomegaly* vs *No Finding*)  
**Notebook de Experimentos:** `notebooks/03_etica_fairness_governanca.ipynb`  
**Integrantes:** Leonardo de Mattos Oliveira (RM: 567749) e Gabriela de Andrade Alves (RM: 567740)  

---

## 1. Limitações e Vieses Identificados no Dataset

A aplicação de redes neurais convolucionais (CNNs) em diagnósticos cardiológicos exige auditoria crítica dos dados de treinamento. No **NIH Chest X-Ray Dataset**, identificamos cinco limitações estruturais com impacto direto na confiabilidade clínica:

1. **Desbalanceamento Severo de Classes:** no conjunto original (112.120 imagens), a classe `Cardiomegaly` representa apenas ~2,47% dos exames (2.776 casos), enquanto `No Finding` ultrapassa 53%. Sem tratamento, o modelo tende a priorizar a acurácia global prevendo quase sempre a classe majoritária, elevando perigosamente os **Falsos Negativos**.
2. **Ruído de Rótulos (*Label Noise*):** os rótulos do NIH foram extraídos automaticamente por processamento de linguagem natural (NLP) a partir de laudos radiológicos textuais, com taxa estimada de erro superior a 10% em certas patologias, não sendo confirmados por ecocardiograma ou consenso de múltiplos radiologistas.
3. **Viés Demográfico e de Representatividade:** o dataset provém de um único centro clínico nos EUA (NIH Clinical Center), não inclui atributos de **raça/etnia** ou nível socioeconômico, e apresenta assimetria etária (pacientes com cardiomegalia concentram-se acima de 55 anos). Isso limita a generalização para a população brasileira e para pacientes mais jovens.
4. **Correlação Espúria por Projeção Radiográfica (`AP` vs `PA`):** radiografias em incidência **AP (anteroposterior)** — geralmente feitas em pacientes acamados ou em UTI — ampliam geometricamente a silhueta cardíaca em comparação à projeção padrão **PA (póstero-anterior)**. Modelos de Visão Computacional podem aprender atalhos (*shortcut learning*), associando marcações de exame no leito a cardiomegalia em vez de avaliar a anatomia real.
5. **Múltiplos Exames por Paciente:** sem particionamento por `Patient ID`, ocorre vazamento de dados (*data leakage*), mascarando erros de generalização.

---

## 2. Métricas de *Fairness* Aplicadas

Para auditar o comportamento do classificador entre subgrupos sensíveis (**Sexo Biológico: Masculino vs Feminino**, **Faixas Etárias: <50, 50–69, ≥70 anos** e **Projeção: PA vs AP**), aplicamos três métricas formais de equidade implementadas no notebook `03_etica_fairness_governanca.ipynb`:

| Métrica | Definição Matemática | Relevância Clínica no CardioIA | Meta Recomendada |
| :--- | :--- | :--- | :---: |
| **Demographic Parity Difference (DPD)** | $|\,P(\hat{Y}=1 \mid A=a) - P(\hat{Y}=1 \mid A=b)\,|$ | Mede diferença na taxa de alertas positivos entre grupos. Deve ser interpretada com cautela quando a prevalência real da doença difere entre grupos (ex.: idade). | $< 0{,}10$ (em grupos de prevalência similar) |
| **Equal Opportunity Difference (EOD)** | $|\,\text{TPR}_{A=a} - \text{TPR}_{A=b}\,|$ | **Métrica prioritária na saúde.** Mede a disparidade de **Recall (Sensibilidade)** entre subgrupos. Diferença alta indica que um grupo sofre mais **subdiagnóstico (falsos negativos)**. | $< 0{,}05$ |
| **Equalized Odds Difference** | $\max(|\Delta\text{TPR}|, |\Delta\text{FPR}|)$ | Garante equilíbrio simultâneo entre sensibilidade (TPR) e taxa de alarmes falsos (FPR) entre os subgrupos. | $< 0{,}08$ |

Adicionalmente, monitoramos o **Disparate Impact Ratio (DIR)** ($\min \text{SR} / \max \text{SR}$, referência $\ge 0{,}80$ pela regra dos quatro quintos) e a matriz de confusão estratificada por subgrupo.

---

## 3. Práticas de Mitigação Implementadas e Recomendadas

1. **Pré-processamento (In-data):**
   - **Patient-Level Split (`StratifiedGroupKFold`):** elimina vazamento de dados entre treino e teste.
   - **Amostragem Estratificada:** balanceamento entre `Cardiomegaly` e `Normal` preservando proporções demográficas.
   - **Normalização de Contraste (CLAHE):** reduz variações causadas por diferentes equipamentos de raio-X.
2. **Treinamento (In-processing):**
   - Uso de `class_weight` proporcional ao inverso da frequência de classe quando treinado em bases desbalanceadas.
   - *Data Augmentation* anatomicamente válido (sem espelhamento horizontal).
3. **Pós-processamento (Post-processing — demonstrado no Notebook 03):**
   - **Calibração de Limiar por Subgrupo (*Group-Specific Threshold Optimization*):** ajuste fino do limiar de decisão ($\tau_g$) sobre a probabilidade prevista para igualar o **Recall (Equal Opportunity)** entre os subgrupos sensíveis (ex.: reduzindo a lacuna de sensibilidade entre sexo masculino e feminino ou entre projeções `PA` e `AP` sem degradar a acurácia global).
4. **Explicabilidade (XAI):**
   - Integração de mapas **Grad-CAM** (Parte 2) para auditar visualmente se a CNN está focando na silhueta cardíaca e não em rótulos de texto, eletrodos ou bordas da imagem.

---

## 4. Governança, Privacidade e Responsabilidade Ética

Para uma futura transição do protótipo **CardioIA** para ambiente hospitalar real, devem ser observados quatro pilares de governança:

- **LGPD (Lei nº 13.709/2018):** exames radiológicos e metadados associados constituem **dados pessoais sensíveis de saúde** (Art. 5º, II e Art. 11). Exigem anonimização rigorosa de metadados DICOM (*de-identification*), consentimento informado ou base legal de tutela da saúde, criptografia em trânsito (TLS) e retenção mínima.
- **Supervisão Humana (*Human-in-the-Loop*):** o protótipo atua estritamente como **sistema de apoio à triagem e priorização de fila**, nunca como diagnóstico autônomo. A interface web e o aplicativo mobile exibem explicitamente o aviso de que a decisão clínica final pertence ao médico cardiologista/radiologista.
- **Regulamentação Sanitária (ANVISA RDC nº 657/2022):** softwares que auxiliam diagnóstico médico enquadram-se como **SaMD (*Software as a Medical Device*)**, demandando validação clínica prospectiva multicêntrica e rastreabilidade de versões do modelo (*MLOps*).
- **Monitoramento Contínuo (*Drift & Fairness Monitoring*):** auditoria periódica em produção para detectar queda de desempenho (*model drift*) ou surgimento de disparidades demográficas em novas populações atendidas.
