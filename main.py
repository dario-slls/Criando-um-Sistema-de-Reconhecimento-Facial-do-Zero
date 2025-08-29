from src.data_loader import load_datasets
from src.model import create_model
from src.train import train_model
from src.predict import predict_image

def main():
    # 1. Carregar dataset
    train_ds, val_ds, class_names = load_datasets()
    print("Classes detectadas:", class_names)

    # 2. Criar modelo
    model = create_model(num_classes = len(class_names))

    # 3. Treinar modelo
    history = train_model(model, train_ds, val_ds, epochs = 5)

    # 4. Testar predição em uma imagem de exemplo
    img_path = f"dataset/images/val/{class_names[0]}/01.jpg"
    class_index, probs = predict_image(img_path)
    print(f"Predição: {class_names[class_index]} | Probabilidades: {probs}")

if __name__ == "__main__":
    main()
