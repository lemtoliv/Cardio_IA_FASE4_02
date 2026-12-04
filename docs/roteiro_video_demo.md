# Roteiro de Vídeo Demonstrativo (Máx. 3 minutos) — Ir Além 2

**Objetivo:** apresentar o funcionamento integrado do aplicativo mobile **CardioIA (React Native)** comunicando-se com o **Backend Flask** e exibindo a classificação da CNN.

| Tempo | Cena / Tela | O que mostrar e falar |
| :--- | :--- | :--- |
| **0:00 – 0:25** | Apresentação + Arquitetura | Apresente a equipe e o objetivo da Fase 4 do CardioIA: classificar radiografias de tórax (*Cardiomegalia* vs *Normal*) com Visão Computacional. Mostre brevemente o repositório no GitHub. |
| **0:25 – 0:55** | Terminal + Backend Flask | Mostre o comando `python app.py` rodando na porta `5000` e acesse `/api/health` (ou a interface web em `http://localhost:5000`) confirmando o carregamento do modelo CNN (`.keras`). |
| **0:55 – 1:45** | App React Native — Upload | Abra o app no emulador ou celular (Expo Go). Clique em **Testar** para validar a conexão com o Flask. Toque em **Galeria**, selecione uma radiografia de teste e mostre o preview da imagem. |
| **1:45 – 2:30** | Exibição do Resultado | Toque em **Analisar com CNN**. Destaque o banner com a categoria detectada (`Cardiomegalia` ou `Normal`), nível de risco, percentual de confiança, barra de probabilidade e orientação clínica simulada. Repita rapidamente com uma imagem da outra classe (opcional). |
| **2:30 – 2:55** | Ética e Encerramento | Aponte o **aviso ético** exibido no rodapé do resultado (apoio à decisão, *Human-in-the-Loop*, sem substituir diagnóstico médico) e encerre agradecendo. |
