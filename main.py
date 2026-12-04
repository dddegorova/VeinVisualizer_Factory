
import sys
import csv
import math
import argparse
import subprocess

from config import (
    TARGET_SCRIPT,
    TARGET_DIR,
    WORK_X,
    WORK_Y,
    Z_SHIFT_MM
)

from grbl_control import GRBLController


# запускаем камеру и нейросеть, забираем координаты из csv

def get_coordinates():

    # запоминаем старые файлы, чтобы случайно не взять
    # координаты с предыдущего запуска

    old_files = set(
        TARGET_DIR.glob("coordinates_*.csv")
    )

    print("Запускаем камеру и нейросеть")

    subprocess.run(
        [
            sys.executable,
            str(TARGET_SCRIPT),
            "--headless"
        ],
        check=True
    )

    # ищем новый файл с координатами

    new_files = set(
        TARGET_DIR.glob("coordinates_*.csv")
    ) - old_files

    if len(new_files) != 1:
        raise RuntimeError(
            "Не удалось получить новые координаты"
        )

    csv_path = new_files.pop()

    with open(csv_path, newline="") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 1:
        raise RuntimeError("Некорректный csv")

    data = rows[0]

    x = float(data["machine_x_mm"])
    y = float(data["machine_y_mm"])

    # проверяем, что нейросеть не выдала какую-нибудь ерунду

    if not all(map(math.isfinite, (x, y))):
        raise RuntimeError("Некорректные координаты")

    if data["inside_work_area"] != "True":
        raise RuntimeError("Точка вне рабочей области")

    if not (0 <= x <= WORK_X and 0 <= y <= WORK_Y):
        raise RuntimeError("Выход за рабочую область")

    return x, y


# отдельный режим для испытания двигателей на пустом стенде

def bench_test():

    grbl = GRBLController()

    try:

        grbl.connect()

        print("Начальное состояние:", grbl.get_status())

        if input("Стенд пустой, запускаем хоуминг? YES: ") != "YES":
            return

        grbl.homing()

        dx = float(input("Сдвиг по x (мм): "))
        dy = float(input("Сдвиг по y (мм): "))

        grbl.bench_move_xy(dx, dy)

        print("Конечное состояние:", grbl.get_status())

    except KeyboardInterrupt:

        grbl.stop()
        print("Остановлено пользователем")

    except Exception as error:

        grbl.stop()
        print("Ошибка:", error)

    finally:

        grbl.close()


# основная программа

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bench-test",
        action="store_true"
    )

    args = parser.parse_args()

    print("Запуск визуализатора вен")

    if args.bench_test:

        bench_test()
        return

    # получаем координаты найденной точки

    x, y = get_coordinates()

    print("\nПолученные координаты:")

    print(f"X = {x:.3f} мм")
    print(f"Y = {y:.3f} мм")

    # величина сдвига по z берётся из config.py

    print(f"Планируемый сдвиг Z = {Z_SHIFT_MM} мм")

    print("\nОбработка завершена")


if __name__ == "__main__":
    main()
