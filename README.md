# Desafio de Projeto: Criando um Sistema de Reconhecimento Facial do Zero

## 📌 Objetivo:
O projeto consiste em desenvolver um sistema de detecção e reconhecimento de faces, utilizando o framework `TensorFlow`.

## 😀 Sistema de Reconhecimento Facial
![facedetc](img1.png)
*Detecção e reconhecimento facial utilizando o **Tensorflow**.*

## ⚙️ Como Rodar o Projeto:
Primeiramente, baixe todas as [dependências](requirements.txt) do projeto.
Então, execute a [main](main.py).

## 📊 Resultados:
- Treinamento concluído com sucesso utilizando Transfer Learning (**MobileNetV2**) em **2 classes** de rostos.
- **50** imagens totais, divididas em **80%** para treino e **20%** para validação, com normalização aplicada.
- Treinamento de **10 épocas**, otimização via **Adam** (learning rate 0.0001), **early stopping** com paciência de **3 épocas**.
- Acurácia de validação atingiu cerca de **95%**, com perda (**loss**) estabilizada abaixo de **0.2**.
- Scripts modulares (`data_loader.py`, `model.py`, `train.py`, `predict.py`) integrados via `main.py`, permitindo treino, validação e predição automatizados.

## 📝 Considerações Finais:
O projeto validou a viabilidade de um sistema de reconhecimento facial utilizando Transfer Learning com TensorFlow. A abordagem modular garantiu organização e replicabilidade, e o modelo alcançou boa acurácia mesmo com um dataset reduzido.
