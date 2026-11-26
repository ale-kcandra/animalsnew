import os
import numpy as np
from PIL import Image

CLASS_NAMES = []  # сюда программа сама запишет имена животных
IMG_WIDTH = 64    # ширина картинки
IMG_HEIGHT = 64   # высота картинки

def input_from_picture(picture_path):
    img = Image.open(picture_path).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.LANCZOS)
    pixels = np.array(img, dtype=float)
    
    # нормализация, чтобы сеть не сходила с ума от ярких пикселей
    pixels = (pixels - np.mean(pixels)) / (np.std(pixels) + 1e-5)
    pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min() + 1e-5)
    pixels = (pixels * 0.98) + 0.01
    
    return pixels.ravel()  # вытягиваем в один длинный список

class AnimalDataset:
    def __init__(self, train_folder):
        self.files = []   # пути к картинкам
        self.labels = []  # правильные ответы (0, 1, 2...)
        
        if not os.path.exists(train_folder):
            print(f"ошибка: папка {train_folder} не существует!")
            return
            
        # ищем папки с животными внутри train
        folders = [f for f in os.listdir(train_folder) if os.path.isdir(os.path.join(train_folder, f))]
        
        if not folders:
            print(f"ошибка: в папке {train_folder} нет папок с животными!")
            return
            
        global CLASS_NAMES
        CLASS_NAMES = folders  # запоминаем названия папок
        
        # проходимся по каждой папке и собираем картинки
        for label_index, animal in enumerate(CLASS_NAMES):
            animal_folder = os.path.join(train_folder, animal)
            for file_name in os.listdir(animal_folder):
                if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.files.append(os.path.join(animal_folder, file_name))
                    self.labels.append(label_index)

    def __len__(self):
        return len(self.files)  # сколько всего картинок

    def __getitem__(self, idx):
        # возвращаем картинку и её номер класса
        return input_from_picture(self.files[idx]), self.labels[idx]