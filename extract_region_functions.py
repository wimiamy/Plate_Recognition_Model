import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import numpy as np


def get_region(bin_region, gray_region, brightness_threshold = None, feedback = False):
    drawn_lines = cv2.cvtColor(bin_region.copy(), cv2.COLOR_GRAY2RGB)
    #Берем среднее по столбцу
    col_means = np.mean(bin_region, axis=0)


    avg_brightness = np.mean(bin_region) 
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
            cv2.line(drawn_lines, (i,0), (i,bin_region.shape[0]-1), (0,255,0), 1)
        else:
            characters_coords_mask.append(i)
    #Тут мы напишем разбиение номера на цифры
    def get_ranges(coords_mask, threshold):
        ranges_list = []

        #Будем идти задом-наперед
        curr_coordinate = coords_mask[-1]
        curr_range = [curr_coordinate]
    
        for coordinate in range(len(coords_mask) -2, -1, -1):
            prev_coordinate = coords_mask[coordinate]
            if curr_coordinate - prev_coordinate <= threshold:
                curr_range.append(prev_coordinate)
            else:
                size = max(curr_range) - min(curr_range)
                print(size)
                if size > bin_region.shape[1]/10:
                    ranges_list.append([min(curr_range), max(curr_range)])
                curr_range = []
            curr_coordinate = prev_coordinate

        #last symbol fallback
        size = max(curr_range) - min(curr_range)
        print(size)
        if size > bin_region.shape[1]/10:
            ranges_list.append([min(curr_range), max(curr_range)])
        curr_range = []
        print(ranges_list)
        return [ranges_list[i] for i in range(len(ranges_list) -1, -1, -1)]
    #Получаем изображения по range
    def get_image(width_range, plate):
        pos_min = min(width_range)
        pos_max = max(width_range)
        number_image = plate[0:plate.shape[0], pos_min-1:pos_max+1]
        return number_image
    ranges_list = get_ranges(characters_coords_mask, 1)
    images_list = [get_image(range, gray_region) for range in ranges_list]
    bin_images_list = [get_image(range, bin_region) for range in ranges_list]
    return drawn_lines, characters_coords_mask, ranges_list, images_list, bin_images_list