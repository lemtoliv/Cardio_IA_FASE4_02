# Relatório Técnico — Parte 1: Pré-processamento e Organização de Imagens Médicas

**Projeto:** CardioIA — Fase 4 (Coração em Imagens: Diagnóstico com Visão Computacional)  
**Dataset:** NIH Chest X-Ray Dataset (Recorte Cardiológico: *Cardiomegaly* vs *No Finding*)  
**Integrantes:** Leonardo de Mattos Oliveira (RM: 567749) e Gabriela de Andrade Alves (RM: 567740)  

---

## 1. Contextualização e Escolha do Dataset

O **NIH Chest X-Ray Dataset** (*National Institutes of Health Clinical Center*), disponibilizado publicamente no Kaggle (`nih-chest-xrays/data`), reúne mais de 112.000 radiografias frontais de tórax de 30.805 pacientes únicos, acompanhadas de metadados clínicos (`Patient ID`, `Patient Age`, `Patient Gender`, `View Position` e `Finding Labels`).

Para alinhar o projeto ao domínio cardiológico da plataforma **CardioIA**, definiu-se um problema de **classificação binária**:
- **Classe 1 — `Cardiomegaly` (Cardiomegalia):** aumento patológico da silhueta cardíaca (índice cardiotorácico > 0,5), frequentemente associado a insuficiência cardíaca, hipertensão arterial crônica e miocardiopatias.
- **Classe 0 — `No Finding` (Normal):** radiografias sem achados patológicos registrados.

**Justificativa da escolha:** além de ser um benchmark consolidado em Visão Computacional aplicada à saúde, o dataset disponibiliza atributos demográficos (sexo e idade) e identificadores de paciente, viabilizando:
1. Divisão rigorosa sem vazamento de dados (*patient-level split*);
2. Avaliação de *Transfer Learning* com arquiteturas clássicas (ResNet50 / VGG16);
3. Auditoria de equidade (*fairness*) por subgrupos demográficos no **Ir Além 1**.

---

## 2. Pipeline de Pré-processamento e Justificativas Técnicas

O pipeline implementado no notebook `notebooks/01_preprocessamento_nih_chest_xray.ipynb` segue seis etapas sequenciais:

### 2.1. Filtragem e Curadoria de Metadados
- **Ação:** seleção de registros cuja coluna `Finding Labels` contenha `Cardiomegaly` (classe positiva) ou exclusivamente `No Finding` (classe negativa). Remoção de registros com idades inconsistentes (ex.: > 100 anos, erro conhecido de anotação no NIH) ou arquivos corrompidos.
- **Justificativa:** reduz ruído de rótulos (*label noise*) e evita que amostras corrompidas comprometam o treinamento. Como o dataset original é altamente desbalanceado (~2,5% de cardiomegalia), aplicou-se subamostragem controlada da classe majoritária (*undersampling* estratificado por sexo e idade) para criar um conjunto gerenciável no Google Colab (~2.000 a 4.000 imagens), preservando representatividade clínica.

### 2.2. Conversão de Formato e Padronização de Canais (RGB)
- **Ação:** leitura das imagens originais (em sua maioria PNG 8-bit em escala de cinza ou RGBA) e conversão uniforme para **RGB de 3 canais** no formato PNG sem perdas.
- **Justificativa:** modelos pré-treinados no ImageNet (como ResNet50 e VGG16) exigem tensores de entrada com 3 canais `(H, W, 3)`. O formato PNG preserva detalhes sutis das bordas cardíacas sem artefatos de compressão JPEG.

### 2.3. Realce de Contraste Local (CLAHE)
- **Ação:** aplicação opcional de **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*, `clipLimit=2.0`, `tileGridSize=(8, 8)`) no canal de luminância antes da replicação RGB.
- **Justificativa:** radiografias de diferentes aparelhos apresentam variações de exposição e brilho. O CLAHE melhora o contraste local entre o mediastino/coração e os campos pulmonares sem amplificar excessivamente o ruído de fundo.

### 2.4. Redimensionamento (`224 × 224` pixels)
- **Ação:** redimensionamento das imagens originais (`1024 × 1024`) para `224 × 224` utilizando interpolação `cv2.INTER_AREA`.
- **Justificativa:** `224 × 224` é a resolução nativa de entrada de arquiteturas como VGG16 e ResNet50, reduzindo o consumo de memória VRAM em ~20x em relação à imagem original sem perder a geometria macroscópica necessária para avaliar o tamanho da silhueta cardíaca. A interpolação `INTER_AREA` minimiza *aliasing* na redução de escala.

### 2.5. Normalização de Intensidade
- **Ação:** reescalonamento dos pixels de `[0, 255]` para `[0.0, 1.0]` (divisão por `255.0`) na CNN treinada do zero, e uso da função de pré-processamento específica (`preprocess_input`) nos modelos de *Transfer Learning*.
- **Justificativa:** estabiliza os gradientes durante o *backpropagation*, acelera a convergência do otimizador Adam e alinha a distribuição de entrada às estatísticas do conjunto ImageNet.

### 2.6. Divisão Estratificada por Paciente (Treino / Validação / Teste)
- **Ação:** particionamento em **70% Treino / 15% Validação / 15% Teste** utilizando `StratifiedGroupKFold` agrupado por `Patient ID`.
- **Justificativa:** no NIH Chest X-Ray, um mesmo paciente pode possuir múltiplos exames. Uma divisão aleatória simples colocaria radiografias do mesmo paciente no treino e no teste, causando **vazamento de dados (*data leakage*)** e métricas artificialmente infladas. O split por paciente garante validação clinicamente honesta.

| Conjunto | Proporção | Finalidade | Garantia |
| :--- | :---: | :--- | :--- |
| **Treino** | 70% | Ajuste de pesos e *Data Augmentation* | 0 pacientes em comum com Val/Test |
| **Validação** | 15% | Seleção de hiperparâmetros, *Early Stopping* e *ModelCheckpoint* | 0 pacientes em comum com Train/Test |
| **Teste** | 15% | Avaliação final imparcial e auditoria de *Fairness* | Intocado durante o treinamento |

### 2.7. *Data Augmentation* Clinicamente Seguro (Apenas no Treino)
- **Ação:** rotações leves (`±7°`), pequenos deslocamentos (`±5%`), zoom suave (`±5%`) e variação discreta de brilho (`±10%`).
- **Justificativa:** **não foi aplicado espelhamento horizontal (`horizontal_flip`)**, pois o coração possui assimetria anatômica (ápice voltado para a esquerda, exceto em *situs inversus* raro). Evitar transformações anatomicamente inválidas é uma boa prática essencial em Visão Computacional médica.

---

## 3. Estrutura Organizada de Saída

Após a execução do notebook, os dados ficam estruturados em disco no padrão compatível com `tf.keras.utils.image_dataset_from_directory`:

```text
data/processed/
├── metadata_splits.csv        # Metadados completos (Patient ID, Age, Gender, label, split, filepath)
├── train/
│   ├── Normal/
│   └── Cardiomegaly/
├── val/
│   ├── Normal/
│   └── Cardiomegaly/
└── test/
    ├── Normal/
    └── Cardiomegaly/
```

Essa organização padronizada permite reprodutibilidade direta na **Parte 2 (Modelagem CNN & Transfer Learning)** e rastreabilidade demográfica para o **Ir Além 1 (Ética e Governança)**.
