import os
import time
import csv
import argparse
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
from picamera2 import Picamera2



# НАСТРОЙКИ ПРОЕКТА


PROJECT = "/home/dasha/vein_project"

MODEL_PATH = PROJECT + "/vein_unet.onnx"
CALIBRATION_PATH = PROJECT + "/calibration_data/homography.npz"

CAMERA_WIDTH = 1296
CAMERA_HEIGHT = 972

MODEL_SIZE = 256
CAPTURE_SECONDS = 40

VEIN_THRESHOLD = 0.45
SKIN_THRESHOLD = 0.35

WORK_WIDTH_MM = 35.0
WORK_HEIGHT_MM = 160.0

# Каналы модели:
# 0 — Vein
# 1 — Background
# 2 — Skin
# 3 — Hair


# ==========================================
# ПАПКИ ДЛЯ РЕЗУЛЬТАТОВ
# ==========================================

for folder in [
    "output/original",
    "output/masks",
    "output/targets"
]:
    os.makedirs(os.path.join(PROJECT, folder), exist_ok=True)


# ==========================================
# ЗАГРУЗКА МОДЕЛИ
# ==========================================

print("Загрузка U-Net...")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Модель загружена.")
print("Вход:", session.get_inputs()[0].shape)
print("Выход:", session.get_outputs()[0].shape)


# ==========================================
# ЗАГРУЗКА КАЛИБРОВКИ
# ==========================================

calibration = np.load(CALIBRATION_PATH)

H = calibration["homography"]

image_width = int(calibration["image_width"])
image_height = int(calibration["image_height"])

work_width = float(calibration["work_width_mm"])
work_height = float(calibration["work_height_mm"])

if (image_width, image_height) != (CAMERA_WIDTH, CAMERA_HEIGHT):
    raise RuntimeError(
        "Разрешение камеры не совпадает с разрешением калибровки!"
    )

if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
    raise RuntimeError("Матрица калибровки некорректна.")

print("\nКалибровка загружена.")
print("Рабочая область:", work_width, "x", work_height, "мм")


# ==========================================
# ПРЕДОБРАБОТКА И ИНФЕРЕНС
# ==========================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def predict(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    enhanced = clahe.apply(gray)

    resized = cv2.resize(
        enhanced,
        (MODEL_SIZE, MODEL_SIZE),
        interpolation=cv2.INTER_AREA
    )

    tensor = resized.astype(np.float32) / 255.0
    tensor = tensor[None, None, :, :]

    result = session.run(
        [output_name],
        {input_name: tensor}
    )[0]

    probabilities = result[0]

    vein_small = probabilities[0]
    skin_small = probabilities[2]

    vein_probability = cv2.resize(
        vein_small,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    skin_probability = cv2.resize(
        skin_small,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    return vein_probability, skin_probability


# ==========================================
# ОПРЕДЕЛЕНИЕ ЦЕНТРА РУКИ
# ==========================================

def find_hand_center(skin_probability):

    skin = np.uint8(skin_probability > SKIN_THRESHOLD)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (21, 21)
    )

    skin = cv2.morphologyEx(
        skin,
        cv2.MORPH_CLOSE,
        kernel
    )

    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        skin,
        connectivity=8
    )

    if count <= 1:
        return CAMERA_WIDTH // 2, CAMERA_HEIGHT // 2

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    x = stats[largest, cv2.CC_STAT_LEFT]
    y = stats[largest, cv2.CC_STAT_TOP]
    w = stats[largest, cv2.CC_STAT_WIDTH]
    h = stats[largest, cv2.CC_STAT_HEIGHT]

    return int(x + w / 2), int(y + h / 2)


# ==========================================
# ПОИСК ПОДХОДЯЩЕЙ ВЕНЫ
# ==========================================

def find_target(vein_probability, skin_probability):

    hand_center = find_hand_center(skin_probability)

    skin = np.uint8(skin_probability > SKIN_THRESHOLD)

    # Ограничиваем поиск областью руки.
    # Небольшое расширение оставляет возможность
    # учитывать пиксели самой вены.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (31, 31)
    )

    skin_expanded = cv2.dilate(skin, kernel)

    has_skin = np.count_nonzero(skin) > 100

    threshold_used = VEIN_THRESHOLD

    vein_mask = np.uint8(
        vein_probability >= threshold_used
    )

    if has_skin:
        vein_mask = vein_mask & skin_expanded

    # Если маска слишком мала, пробуем более мягкий порог.
    if np.count_nonzero(vein_mask) < 20:

        threshold_used = 0.30

        vein_mask = np.uint8(
            vein_probability >= threshold_used
        )

        if has_skin:
            vein_mask = vein_mask & skin_expanded

    # Убираем небольшие шумовые фрагменты.
    vein_mask = cv2.morphologyEx(
        vein_mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8)
    )

    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        vein_mask,
        connectivity=8
    )

    candidates = []

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area < 12:
            continue

        component = np.uint8(labels == i)

        # Расстояние до границ компонента.
        # Максимум соответствует наиболее толстому участку.
        distance = cv2.distanceTransform(
            component,
            cv2.DIST_L2,
            5
        )

        _, radius, _, max_location = cv2.minMaxLoc(distance)

        x, y = max_location

        distance_to_center = np.hypot(
            x - hand_center[0],
            y - hand_center[1]
        )

        candidates.append({
            "x": x,
            "y": y,
            "radius": radius,
            "distance": distance_to_center,
            "area": area
        })

    if not candidates:
        return None, vein_mask, hand_center, threshold_used

    # Сначала определяем самый толстый найденный участок.
    maximum_radius = max(
        c["radius"] for c in candidates
    )

    # Оставляем достаточно толстые участки.
    thick_candidates = [
        c for c in candidates
        if c["radius"] >= maximum_radius * 0.65
    ]

    # Среди них выбираем ближайший к центру руки.
    best = min(
        thick_candidates,
        key=lambda c: c["distance"]
    )

    return best, vein_mask, hand_center, threshold_used


# ==========================================
# ПЕРЕВОД ПИКСЕЛЕЙ В МИЛЛИМЕТРЫ
# ==========================================

def pixel_to_mm(x, y):

    point = H @ np.array(
        [x, y, 1.0],
        dtype=np.float64
    )

    if abs(point[2]) < 1e-12:
        raise ValueError("Невозможно преобразовать координаты.")

    mm_x = point[0] / point[2]
    mm_y = point[1] / point[2]

    return float(mm_x), float(mm_y)


# ==========================================
# ОСНОВНАЯ ПРОГРАММА
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Работа без окон изображения"
    )

    args = parser.parse_args()

    show_windows = not args.headless

    print("\nЗапуск камеры...")

    camera = Picamera2()

    config = camera.create_video_configuration(
        main={
            "size": (CAMERA_WIDTH, CAMERA_HEIGHT),
            "format": "BGR888"
        }
    )

    camera.configure(config)
    camera.start()

    time.sleep(2)

    print("\nКамера работает.")
    print("Поиск вен начнётся на 40 секунд.")
    print("Для досрочной остановки нажми Q.")

    start_time = time.monotonic()

    final_frame = None
    final_vein_probability = None
    final_skin_probability = None

    try:

        while True:

            frame = camera.capture_array()

            if frame.shape[:2] != (
                CAMERA_HEIGHT,
                CAMERA_WIDTH
            ):
                raise RuntimeError(
                    "Получено неожиданное разрешение камеры: "
                    + str(frame.shape)
                )

            vein_probability, skin_probability = predict(frame)

            elapsed = time.monotonic() - start_time
            remaining = max(0, CAPTURE_SECONDS - elapsed)

            if elapsed >= CAPTURE_SECONDS:

                final_frame = frame.copy()
                final_vein_probability = vein_probability.copy()
                final_skin_probability = skin_probability.copy()

                break

            if show_windows:

                live_mask = np.uint8(
                    vein_probability >= VEIN_THRESHOLD
                )

                preview = frame.copy()

                preview[live_mask > 0] = (
                    0, 255, 0
                )

                preview = cv2.addWeighted(
                    frame,
                    0.60,
                    preview,
                    0.40,
                    0
                )

                cv2.putText(
                    preview,
                    f"Time: {remaining:.1f} sec",
                    (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    preview,
                    "Vein detection",
                    (25, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.imshow(
                    "Vein detection",
                    preview
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Остановлено пользователем.")
                    return

    finally:

        camera.stop()

        if show_windows:
            cv2.destroyAllWindows()

    # ======================================
    # ОБРАБОТКА ФИНАЛЬНОГО СНИМКА
    # ======================================

    print("\n40 секунд завершены. Обработка снимка...")

    target, vein_mask, hand_center, threshold_used = find_target(
        final_vein_probability,
        final_skin_probability
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    original_path = (
        PROJECT + f"/output/original/hand_{timestamp}.jpg"
    )

    mask_path = (
        PROJECT + f"/output/masks/mask_{timestamp}.png"
    )

    target_path = (
        PROJECT + f"/output/targets/target_{timestamp}.jpg"
    )

    cv2.imwrite(original_path, final_frame)
    cv2.imwrite(mask_path, vein_mask * 255)

    result_image = final_frame.copy()

    # Отмечаем центр руки.
    cv2.circle(
        result_image,
        hand_center,
        9,
        (255, 0, 0),
        2
    )

    if target is None:

        cv2.putText(
            result_image,
            "NO VEIN TARGET FOUND",
            (25, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        print("Не удалось найти подходящий участок вены.")

    else:

        x = target["x"]
        y = target["y"]

        mm_x, mm_y = pixel_to_mm(x, y)

        in_area = (
            0 <= mm_x <= work_width
            and 0 <= mm_y <= work_height
        )

        # Отмечаем найденную точку.
        cv2.circle(
            result_image,
            (x, y),
            14,
            (0, 255, 255),
            3
        )

        cv2.drawMarker(
            result_image,
            (x, y),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            25,
            3
        )

        cv2.putText(
            result_image,
            f"Pixel: ({x}, {y})",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            result_image,
            f"mm: ({mm_x:.2f}, {mm_y:.2f})",
            (25, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        print("\n===== РЕЗУЛЬТАТ =====")
        print("Центр руки, пиксели:", hand_center)
        print("Целевая точка, пиксели:", (x, y))
        print("Толщина по distance transform:", target["radius"] * 2)
        print("Порог вероятности:", threshold_used)
        print(f"Координата X: {mm_x:.3f} мм")
        print(f"Координата Y: {mm_y:.3f} мм")

        print(
            "Точка внутри рабочей области:",
            "ДА" if in_area else "НЕТ"
        )

        if not in_area:

            cv2.putText(
                result_image,
                "OUTSIDE CALIBRATION AREA",
                (25, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        csv_path = (
            PROJECT + f"/output/targets/coordinates_{timestamp}.csv"
        )

        with open(csv_path, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "pixel_x",
                "pixel_y",
                "machine_x_mm",
                "machine_y_mm",
                "inside_work_area",
                "vein_threshold"
            ])

            writer.writerow([
                x,
                y,
                mm_x,
                mm_y,
                in_area,
                threshold_used
            ])

        print("CSV:", csv_path)

    cv2.imwrite(target_path, result_image)

    print("\n===== СОХРАНЁННЫЕ ФАЙЛЫ =====")
    print("Исходное фото:", original_path)
    print("Маска вен:", mask_path)
    print("Фото с точкой:", target_path)

    if show_windows:

        cv2.imshow(
            "Final target",
            result_image
        )

        print("\nНажми любую клавишу в окне изображения для завершения.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
