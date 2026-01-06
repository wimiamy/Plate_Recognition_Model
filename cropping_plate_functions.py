from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import numpy as np



def read_the_right_plates(image, min_plate_size,model):
    result = model.predict(image, conf = 0.75)[0]
    valid_plates = [box.xyxy[0].cpu().numpy().astype(int) for box in result.boxes]

    #Смотрим на площадь изображения
    def check_area(valid_plate):
        x1,y1,x2,y2 = valid_plate
        area = abs(x2-x1)*abs(y2-y1)
        return area
    #Теперь получаем список номеров с отбором по площади и выводим None, если номеров нет
    valid_plates = [plate for plate in valid_plates if check_area(plate)> min_plate_size]
    if len(valid_plates) == 0: return []
    return valid_plates


def draw_plate(image, plate_coords):
    x1,y1,x2,y2 = plate_coords
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return image


def plate_preprocess(cropped_plate):
    #Первый этап - переводим в ЧБ
    gray_plate = cv2.cvtColor(cropped_plate, cv2.COLOR_RGB2GRAY)
    #Второй этап - Гауссовский блюр 3 на 3
    blurred_plate = cv2.GaussianBlur(gray_plate, (3,3), 0)

    #Третий этап - Правим контрастность
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5,5))
    enhanced = clahe.apply(blurred_plate)
    
    return enhanced

def improve_quality(image_to_improve, strategy='gaussian'):
    #Начнем с создания изображения для возврата
    improved_image = image_to_improve.copy()
    
    #Первый шаг - blur
    if strategy == 'gaussian':
        improved_image = cv2.GaussianBlur(improved_image, (3,3),0)
    elif strategy == 'bilateral':
        improved_image = cv2.bilateralFilter(improved_image, d=5, sigmaColor=75, sigmaSpace=75)
    else: return ValueError("Invalid strategy: choose 'gaussian' or 'bilateral'")
    
    #Второй шаг - CV2.BINARIZATION
    improved_image = cv2.threshold(
        src=improved_image, 
        thresh=0,                   
        maxval=255, 
        type=cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    #Возвращаем изображение
    return improved_image

def find_plate_contours(cropped_plate, padding):
    #Встроенная функция для поиска 4х угольных контуров
    def find_polygon(edges, cropped_plate):
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        #Сортируем по убыванию площади
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        plate_contour = []
        for contour in contours:
            #Аппроксимируем контур
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.035 * peri, True)
            #Если нашли четырехугольник - это вероятно номерной знак
            if len(approx) == 4 and cv2.contourArea(approx) > 0.15*cropped_plate.shape[0]*cropped_plate.shape[1]  and cv2.isContourConvex(approx) == True:
                plate_contour = approx
                break
        #Проверка на ненахождение контуров
        return plate_contour
    
    # Loose версия с convexHull для заполнения gaps
    def find_polygon_loose(edges, cropped_plate):
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Сортируем по убыванию площади
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        plate_contour = []
        for contour in contours:
            # Обертываем в convexHull для заполнения gaps и выпрямления
            hull = cv2.convexHull(contour)
            # Аппроксимируем hull (peri от hull для consistency)
            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.035 * peri, True)
            # Проверки те же: 4 вершины, площадь >0.15
            if len(approx) == 4 and cv2.contourArea(approx) > 0.15*cropped_plate.shape[0]*cropped_plate.shape[1]  and cv2.isContourConvex(approx) == True:
                plate_contour = approx
                break
        return plate_contour
    strategies = ["bilateral","gaussian"]  # Сначала bilateral, потом gaussian  
    

    
    # Метод 1: Обычный Canny с легким размытием, без закрытия морфологией
    print("Пробуем первый метод")
    for strategy in strategies:
        print(f"  Стратегия: {strategy}")
        binarized = improve_quality(cropped_plate.copy(), strategy=strategy)
        default_edges = cv2.GaussianBlur(cv2.Canny(binarized, 30,150),(5,3),0)
        results = find_polygon(default_edges, cropped_plate)
        if len(results) != 0:
            print("Первый метод сработал!")
            drawn_contours = cv2.drawContours(cv2.cvtColor(cropped_plate.copy(), cv2.COLOR_GRAY2RGB), [results], -1, (0, 255, 0), 1)
            return drawn_contours, default_edges, results
    print("Первый метод не сработал ни на одной стратегии!")

    # Метод 2: Обычный Canny с легким размытием, с закрытием морфологией (3,3)
    print("Пробуем второй метод")
    for strategy in strategies:
        print(f"  Стратегия: {strategy}")
        binarized = improve_quality(cropped_plate.copy(), strategy=strategy)
        default_edges = cv2.GaussianBlur(cv2.Canny(binarized, 30,150),(5,3),0)
        kernel = np.ones((3,3),np.uint8)
        fixed_closed_edges = cv2.morphologyEx(default_edges, cv2.MORPH_CLOSE, kernel)
        results = find_polygon(fixed_closed_edges, cropped_plate)
        if len(results) != 0:
            print("Второй метод сработал!")
            drawn_contours = cv2.drawContours(cv2.cvtColor(cropped_plate.copy(), cv2.COLOR_GRAY2RGB), [results], -1, (0, 255, 0), 1)
            return drawn_contours, fixed_closed_edges, results
    print("Второй метод не сработал ни на одной стратегии!")
    
    # Метод 3: Обычный Canny с легким размытием, с адаптивной морфологией
    print("Пробуем третий метод")
    for strategy in strategies:
        print(f"  Стратегия: {strategy}")
        binarized = improve_quality(cropped_plate.copy(), strategy=strategy)
        default_edges = cv2.GaussianBlur(cv2.Canny(binarized, 30,150),(5,3),0)
        kernel_sized_adaptive = 2*(cropped_plate.shape[1]//60) + 1
        kernel_adaptive = np.ones((kernel_sized_adaptive,kernel_sized_adaptive),np.uint8)
        adaptive_closed_edges = cv2.morphologyEx(default_edges, cv2.MORPH_CLOSE, kernel_adaptive)
        results = find_polygon(adaptive_closed_edges, cropped_plate)
        if len(results) != 0:
            print("Третий метод сработал!")
            drawn_contours = cv2.drawContours(cv2.cvtColor(cropped_plate.copy(), cv2.COLOR_GRAY2RGB), [results], -1, (0, 255, 0), 1)
            return drawn_contours, adaptive_closed_edges, results
    print("Третий метод не сработал ни на одной стратегии!")

    #Метод 4: Пробуем проверить соотношение сторон, если меньше гарантированного значения, берем полученное
    print("Пробуем четвертый метод")
    height = cropped_plate.shape[0]-2*padding - 2
    width = cropped_plate.shape[1] - 2*padding - 2
    if height/width <= 0.29:
        print("Нашли номер по соотношению сторон")
        
        # 1. Создаем контур, охватывающий все изображение
        h, w = cropped_plate.shape[:2]
        plate_contour = np.array([
            [0, 0],       # левый верхний
            [w-1, 0],     # правый верхний (w-1 для корректных индексов)
            [w-1, h-1],   # правый нижний
            [0, h-1]      # левый нижний
        ], dtype=np.int32).reshape((-1, 1, 2))
        
        # 2. Создаем изображение с нарисованным контуром (как в первых методах)
        drawn_contours = cv2.drawContours(
            cv2.cvtColor(cropped_plate.copy(), cv2.COLOR_GRAY2RGB), 
            [plate_contour], 
            -1, 
            (0, 255, 0), 
            2  # толщина линии
        )
        
        # 3. Получаем edges через improve_quality (как в коде)
        edges = improve_quality(cropped_plate.copy(), strategy='bilateral')
        
        # 4. Возвращаем в том же формате, что и успешные методы
        return drawn_contours, edges, plate_contour
    print("Четвертый метод не сработал, возвращаем неудачу(")
    return cropped_plate, default_edges, []

def affine_transform(image, contour):
    if len(contour) == 0:
        return image
    # 1. Преобразуем контур в массив точек и упорядочиваем их
    pts = contour.reshape(4, 2)
    
    # 2. Упорядочиваем точки: [верх-лево, верх-право, низ-право, низ-лево]
    rect = np.zeros((4, 2), dtype="float32")
    
    # Сумма координат: наименьшая = верх-лево, наибольшая = низ-право
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # верх-лево
    rect[2] = pts[np.argmax(s)]  # низ-право
    
    # Разность координат: наименьшая = верх-право, наибольшая = низ-лево
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # верх-право
    rect[3] = pts[np.argmax(diff)]  # низ-лево
    
    # 3. Вычисляем ширину и высоту нового изображения
    (tl, tr, br, bl) = rect
    
    # Ширина = макс(расстояние между левыми и правыми точками)
    width_top = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    width_bottom = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    max_width = max(int(width_top), int(width_bottom))
    
    # Высота = макс(расстояние между верхними и нижними точками)
    height_left = np.sqrt(((bl[0] - tl[0]) ** 2) + ((bl[1] - tl[1]) ** 2))
    height_right = np.sqrt(((br[0] - tr[0]) ** 2) + ((br[1] - tr[1]) ** 2))
    max_height = max(int(height_left), int(height_right))
    
    # 4. Создаем целевые точки для перспективного преобразования
    dst = np.array([
        [0, 0],                      # верх-лево
        [max_width - 1, 0],          # верх-право
        [max_width - 1, max_height - 1],  # низ-право
        [0, max_height - 1]          # низ-лево
    ], dtype="float32")
    
    # 5. Вычисляем матрицу преобразования и применяем
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (max_width, max_height))
    
    return warped