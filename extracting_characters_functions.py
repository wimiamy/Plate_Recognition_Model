import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import numpy as np

def plate_preprocess(cropped_plate):
    #Первый этап - переводим в ЧБ
    gray_plate = cv2.cvtColor(cropped_plate, cv2.COLOR_RGB2GRAY)
    #Второй этап - Гауссовский блюр 3 на 3
    blurred_plate = cv2.GaussianBlur(gray_plate, (3,3), 0)

    #Третий этап - Правим контрастность
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5,5))
    enhanced = clahe.apply(blurred_plate)
    
    return enhanced

def improve_quality(image_to_improve, strategy='gaussian', binar_type='otsu'):
    #Начнем с создания изображения для возврата
    improved_image = image_to_improve.copy()
    
    #Первый шаг - blur
    if strategy == 'gaussian':
        improved_image = cv2.GaussianBlur(improved_image, (3,3),0)
    elif strategy == 'bilateral':
        improved_image = cv2.bilateralFilter(improved_image, d=5, sigmaColor=75, sigmaSpace=75)
    else: return ValueError("Invalid strategy: choose 'gaussian' or 'bilateral'")
    
    if binar_type == 'otsu':
        #Второй шаг - CV2.BINARIZATION
        improved_image = cv2.threshold(
            src=improved_image, 
            thresh=0,                   
            maxval=255, 
            type=cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
        return improved_image
    
    if binar_type == 'adaptive':
        improved_image = cv2.adaptiveThreshold(improved_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, 3)
        #Возвращаем изображение
        return improved_image
    #Если не попали, возвращаем просто изображение
    return improved_image

#Напишем функцию по открытию изображения (ч/б) в нужном ratio
def open_img(image_path, height_to_width_ratio, target_width):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    return resize_img(img, height_to_width_ratio=height_to_width_ratio, target_width=target_width)
#Отдельная функция по resize
def resize_img(img, height_to_width_ratio, target_width):
    img_height, img_width = img.shape[:2]

    #Теперь проверка, чтобы выбрать способ интерполяции

    #Если текущая ширина больше целевой (случай сжатия изображения)
    target_height = (int(target_width*height_to_width_ratio)//4)*4
    if img_width > target_width:
        resized_img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    #Случай для увеличения
    else:
        resized_img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
    
    #Возврат прочтенного изображения
    return resized_img

def cut_n_percents(image, percentages=(2, 2, 2, 2)):
    image = image.copy()
    h, w = image.shape
    c = 1
    
    # Преобразуем проценты в пиксели
    top_px = int(h * percentages[0] / 100)
    bottom_px = int(h * percentages[1] / 100)
    left_px = int(w * percentages[2] / 100)
    right_px = int(w * percentages[3] / 100)
    
    cropped = image[top_px:h-bottom_px, left_px:w-right_px]
    return cropped
def crop_junk(bin_plate, width_range):
    #Координаты 
    start_x_idx = min(width_range)
    end_x_idx = max(width_range)
    y1 = 0
    y2 = bin_plate.shape[0]-1

    #Пропишем обрезку
    last_top = 0
    first_bottom = y2 
    for i in range((y2-y1)//3):
        i_top_row = (bin_plate.copy()[i])[start_x_idx:end_x_idx]
        if min(i_top_row) >= 240:
            last_top = i
    for i in range((y2-y1), 2*(y2-y1)//3, -1):
        i_bottom_row = (bin_plate.copy()[i])[start_x_idx:end_x_idx]
        if min(i_bottom_row) >= 240:
            first_bottom = i
    #print(f"Было: {y1}, {y2-1}.   Стало {last_top}, {first_bottom}.")
    #Получаем vertical cropped
    vertical_cropped = bin_plate.copy()[  last_top:first_bottom, 0:bin_plate.shape[1]]
    #plt.imshow(vertical_cropped)
    #plt.show()
    # Обрезка слева/справа (аналогично rows)
    left_cut = start_x_idx
    right_cut = end_x_idx
    left_range = (end_x_idx - start_x_idx) // 6
    
    def get_col(mat, col_idx):
        res = []
        for i in range(len(mat)):
            res.append(mat[i][col_idx])
        return res
    
    for i in range(left_range):
        i_left_col = get_col(vertical_cropped, i + start_x_idx)  # Column i
        if min(i_left_col) >= 240:
            left_cut = start_x_idx + i
    for i in range(end_x_idx, end_x_idx - left_range, -1):
        i_right_col = vertical_cropped[:, i]
        if min(i_right_col) >= 240:
            right_cut = i
    
    #Возвращаем
    cropped_symbol = bin_plate.copy()[last_top:first_bottom, left_cut:right_cut]
    plt.imshow(cropped_symbol, cmap='gray')
    return left_cut, right_cut, cropped_symbol


def get_symbols(binarized_plate, gray_plate,brightness_threshold = None, feedback = False):
    #Получаем размеры изображение
    h,w = binarized_plate.shape

    binarized_plate = resize_img(binarized_plate.copy(), h/w, 240)
    gray_plate = resize_img(gray_plate.copy(), h/w, 240)

    h,w = binarized_plate.shape

    #cv2.rectangle(binarized_plate, (0, 0), (w-1, h-1), 0, thickness=1)
    #cv2.rectangle(gray_plate, (0, 0), (w-1, h-1), 0, thickness=1)

    drawn_lines = cv2.cvtColor(binarized_plate.copy(), cv2.COLOR_GRAY2RGB)

    #Получаем среднее значение изображение
    avg_brightness = np.mean(binarized_plate)

    # Адаптивный threshold по типу номера
    #print(f"Avg brightness {avg_brightness}")
    #if avg_brightness < 80: brightness_threshold = 1.45
    #elif avg_brightness > 190: brightness_threshold = 1.2
    #else: brightness_threshold = 1.3 - (avg_brightness - 80) * (0.25 / 110)  # 0.2 diff over 110 range
    if not brightness_threshold:
        brightness_threshold = 1.3
    #Берем среднее по столбцу
    col_means = np.mean(binarized_plate, axis=0)
    
    #Чертим
    lines_coords = []
    characters_coords_mask = []
    for i in range(1, len(col_means)-1):
        prev = col_means[i-1]
        curr = col_means[i]
        next = col_means[i+1]
        if curr > brightness_threshold * avg_brightness:
            lines_coords.append(i)
            #Чертим линии
            cv2.line(drawn_lines, (i,0), (i,h-1), (0,255,0), 1)
        else:
            characters_coords_mask.append(i)
    
    
    #Тут мы напишем разбиение номера на цифры
    def get_ranges(coords_mask, threshold):
        ranges_list = []
        curr = coords_mask[0]
        curr_range = [curr]
        for i in range(1,len(coords_mask)):
            #Получаем следующую координату 
            next_curr = coords_mask[i]

            #Получаем разницу в ин
            gap = next_curr - curr

            #Если разница меньше порога, то буква продолжается
            if gap <= threshold:
                curr_range.append(next_curr)
            #Если разница больше порога, но буква еще узкая
            elif  gap > threshold and w/20 < (curr_range[-1] - curr_range[0]) < w/15 and len(ranges_list) == 0:
                curr_range.append(next_curr)
            elif  gap > threshold and w/25 < (curr_range[-1] - curr_range[0]) < w/15 and len(ranges_list) > 0:
                curr_range.append(next_curr)
            #Если разница больше порога, то буква кончается
            else:
                #Если в букве УЖЕ несколько символов, то это буковка, если нет - шум
                if (curr_range[-1] - curr_range[0]) > w/16:
                    #Напишем на проверку на ОЧЕНЬ широкий номер (возможно - склейка)
                    
                    #Получаем первую и последнюю координату обрезанного номера
                    left, right, _ = crop_junk(binarized_plate.copy(), curr_range)
                    if (curr_range[-1] - curr_range[0]) > w/6 and right - left > w/6:
                        middle = int(max(curr_range)+ min(curr_range))//2
                        first_range = [i for i in range(min(curr_range), middle+1)]
                        second_range = [j for j in range(middle+1, max(curr_range))]
                        ranges_list.append(first_range)
                        ranges_list.append(second_range)
                    else:
                        ranges_list.append([left, right])
                curr_range = [next_curr]
            curr = next_curr
        if (curr_range[-1] - curr_range[0]) > w/16:
            #Напишем на проверку на ОЧЕНЬ широкий номер (возможно - склейка)
                    
            #Получаем первую и последнюю координату обрезанного номера
            left, right, _ = crop_junk(binarized_plate.copy(), curr_range)
            if (curr_range[-1] - curr_range[0]) > w/6 and right - left > w/6:
                middle = int(max(curr_range)+ min(curr_range))//2
                first_range = [i for i in range(min(curr_range), middle+1)]
                second_range = [j for j in range(middle+1, max(curr_range))]
                ranges_list.append(first_range)
                ranges_list.append(second_range)
            else:
                ranges_list.append([left, right])
        #Пройдемся по списку range и заполним пробелы, где надо
        #Не будем брать символы слева/справа от первого/последнего интервала
        if len(ranges_list[0:6]) == 6:
            if feedback == True:
                print("Сразу нашли 6 символов")
            return ranges_list[0:6]
        if feedback == True:
            print("Активируем fallback")
        ranges_list_finale = []
        for i in range(1, len(ranges_list)):
            #Берем два соседних интервала
            prev_range = ranges_list[i-1]
            curr_range = ranges_list[i]

            #Посчитаем дистанцию между последним символом первого интервала и первым символом второго интервала
            distance = min(curr_range) - max(prev_range)
  
            #Условие. Должно хватать примерно на символ - между w/20 и w/15 (чтобы не брать склеенные символы)
            if w/15 < distance < w/4:
                insert_range = [max(prev_range) + 1, min(curr_range) - 1]
                ranges_list_finale.append(prev_range)
                ranges_list_finale.append(insert_range)

            else:
                ranges_list_finale.append(prev_range)
        ranges_list_finale.append(ranges_list[-1])
        return ranges_list_finale[0:6]
    
    

    ranges_list = get_ranges(characters_coords_mask, threshold = 1)
    def get_image(width_range, plate):
        pos_min = min(width_range)
        pos_max = max(width_range)
        number_image = plate[0:plate.shape[0], pos_min-1:pos_max+1]
        return number_image
    images_list = [get_image(range, gray_plate) for range in ranges_list]
    bin_images_list = [get_image(range, binarized_plate) for range in ranges_list]
    return drawn_lines, characters_coords_mask, ranges_list, images_list, bin_images_list 

#Напишем функцию для обрезки 
def crop_junk_symbol(symbol):
    #Координаты 
    h,w = symbol.shape

    #Пропишем обрезку
    last_top = 0
    first_bottom = h-1 
    for i in range(h//3):
        i_top_row = (symbol.copy()[i])
        if np.mean(i_top_row) >= 240:
            last_top = i
    for i in range(h-1, 3*h//4, -1):
        i_bottom_row = (symbol.copy()[i])
        if np.mean(i_bottom_row) >= 240:
            first_bottom = i
    #Получаем vertical cropped
    vertical_cropped = symbol.copy()[last_top:first_bottom, 0:w]
    
    # Обрезка слева/справа (аналогично rows)
    left_cut = 0
    right_cut = w-1
    left_range = w // 5
    
    def get_col(mat, col_idx):
        res = []
        for i in range(len(mat)):
            res.append(mat[i][col_idx])
        return res
    
    for i in range(left_range):
        i_left_col = get_col(vertical_cropped, i)  # Column i
        if np.mean(i_left_col) >= 240:
            left_cut = i
    for i in range(w-1, w - left_range - 1, -1):
        i_right_col = vertical_cropped[:, i]
        if np.mean(i_right_col) >= 240:
            right_cut = i
    right_cut_harsh = w - 1
    for i in range(w-1, w - int(2*left_range) - 1, -1):
        means = []
        for i_col in range(6):
            means.append(np.mean(vertical_cropped[:, i-i_col]))
        mean = np.mean(means)
        if mean >= 255:
            right_cut_harsh = i
    
    #Возвращаем
    cropped_symbol = symbol.copy()[last_top:first_bottom, left_cut:min(right_cut, right_cut_harsh)]
    return cropped_symbol
    

#Раздел для контуров
def get_contour(edges, symbol_type = 'number'):
    #Немного adaptive в студию
    threshold_ratio = 0.5 if symbol_type == 'number' else 0.4


    kernel = np.ones((2, 2), np.uint8)
    
    # Морфологическое закрытие (dilate + erode)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        closed_edges, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )

    #Сортируем по убыванию площади
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        height, width = edges.shape
        symbol_middle = y + h//2
        #Проверка на нахождение центра контура примерно в центре и проверка на необходимое отношение высоты символа к изображению
        if (height*0.2 < symbol_middle < height*0.8)   and (h/height >= threshold_ratio):
            return contour
    #Пропишем fallback
    height, width = edges.shape
    contour_new = np.array([[[int(0.02*width), int(0.14 * height)]], [[int(0.98*width), int(0.14 * height)]], [[int(0.98*width), int(0.86*height)]], [[int(0.02*width), int(height*0.86)]]], dtype=np.int32)
    return contour_new

def get_cropped(image, contour):
    x, y, w, h = cv2.boundingRect(contour)
    cropped_symbol = image.copy()[y:y+h,x:x+w]
    return cropped_symbol

import torch, torch.nn as nn
class CNNClassifierNumbers(nn.Module):
    #Тут мы инициализируем модель сверточной нейронной модели (архитектура и входные данные)
    def __init__(self, num_classes=10):
        super().__init__()

        #Определяем структуру CNN
        self.features = nn.Sequential(
            #Сверточный слой 1 (конволюция, функция активации и MaxPooling2d)
            #Поясню за паддинг - если ядро 3*3, а изображение x*y, то после преобразования без паддинга, изображение сожмется на 2 символа (x*y -> (x-2)*(y-2))
            nn.Conv2d(in_channels = 1, out_channels =  32, kernel_size = 3, padding = 1),
            nn.LeakyReLU(negative_slope = 0.01), #Функция активации нейрона
            nn.MaxPool2d(kernel_size = 2), #По сути - шаг объединения полей

            #Сверточный слой 2 (конволюция, функция активации, MaxPooling2d)
            nn.Conv2d(in_channels = 32, out_channels = 128, kernel_size = 3, padding = 1),
            nn.LeakyReLU(negative_slope = 0.01),
            nn.MaxPool2d(kernel_size=2)
        )

        #Прописываем классификационный алгоритм CNN
        self.classifier = nn.Sequential(
            nn.Flatten(),
            #Теперь пропишем размеры изображения
            nn.Linear(128*21*12, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
class CNNClassifierLetters(nn.Module):
    #Тут мы инициализируем модель сверточной нейронной модели (архитектура и входные данные)
    def __init__(self, num_classes=12):
        super().__init__()

        #Определяем структуру CNN
        self.features = nn.Sequential(
            #Сверточный слой 1 (конволюция, функция активации и MaxPooling2d)
            #Поясню за паддинг - если ядро 3*3, а изображение x*y, то после преобразования без паддинга, изображение сожмется на 2 символа (x*y -> (x-2)*(y-2))
            nn.Conv2d(in_channels = 1, out_channels =  32, kernel_size = 3, padding = 1),
            nn.LeakyReLU(negative_slope = 0.01), #Функция активации нейрона
            nn.MaxPool2d(kernel_size = 2), #По сути - шаг объединения полей

            #Сверточный слой 2 (конволюция, функция активации, MaxPooling2d)
            nn.Conv2d(in_channels = 32, out_channels = 128, kernel_size = 3, padding = 1),
            nn.LeakyReLU(negative_slope = 0.01),
            nn.MaxPool2d(kernel_size=2)
        )

        #Прописываем классификационный алгоритм CNN
        self.classifier = nn.Sequential(
            nn.Flatten(),
            #Теперь пропишем размеры изображения
            nn.Linear(128*24*12, 256),
            nn.ReLU(),
            nn.Linear(256, 12)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
def preprocess_image_to_tensor(image, height_to_width_ratio, width):
    #Если не серое, то делаем gray
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    #Делаем ресайз по нужным параметрам
    resized = resize_img(gray, height_to_width_ratio, width)

    #Под тензор
    normalized = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    
    return tensor

def predict_image(model, image, labels, target_size, device, top_k):
    """
    Предсказывает символ на изображении.
    
    Args:
        model: обученная модель PyTorch
        image: входное изображение (numpy array)
        labels: список меток классов (индекс = номер класса)
        target_size: целевой размер (высота, ширина)
        device: устройство для вычислений
        top_k: количество лучших предсказаний для возврата
    
    Returns:
        Если top_k=1: строка с предсказанием
        Иначе: словарь с top_k предсказаниями и их уверенностью
    """
    h, w = target_size
    hw_ratio = h/w

    # 1. Предобработка изображения
    tensor = preprocess_image_to_tensor(image, hw_ratio, w).to(device)
    
    # 2. Предсказание модели
    model.eval()  # Важно: режим инференса
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)[0]
    
    # 3. Получение топ-k предсказаний
    top_probs, top_indices = torch.topk(probabilities, min(top_k, len(labels)))
    
    # 4. Форматирование результата
    if top_k == 1:
        # Возвращаем только лучший результат
        predicted_idx = top_indices[0].item()
        confidence = top_probs[0].item()
        return labels[predicted_idx] if predicted_idx < len(labels) else f"Class_{predicted_idx}"
    else:
        # Возвращаем несколько лучших результатов
        results = {}
        for i in range(len(top_indices)):
            idx = top_indices[i].item()
            prob = top_probs[i].item()
            label = labels[idx] if idx < len(labels) else f"Class_{idx}"
            results[label] = prob
        
        return results