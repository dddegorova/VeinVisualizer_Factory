
import serial
import time

PORT = "/dev/cu.usbmodemFX2348N1"

with serial.Serial(PORT, 115200, timeout=0.5) as board:
    time.sleep(2)
    board.reset_input_buffer()

    print("✅ Arduino подключена")

    def status():
        board.write(b"?")
        deadline = time.monotonic() + 3

        while time.monotonic() < deadline:
            line = board.readline().decode(
                errors="replace"
            ).strip()

            if line.startswith("<"):
                return line

        raise TimeoutError("Нет ответа GRBL")

    def command(cmd, timeout=5):
        board.write((cmd + "\n").encode())
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            line = board.readline().decode(
                errors="replace"
            ).strip()

            if line:
                print("GRBL:", line)

            if line == "ok":
                return

            if line.upper().startswith("ALARM"):
                raise RuntimeError(line)

            if line.startswith("error:"):
                raise RuntimeError(line)

        raise TimeoutError("Команда не завершилась")

    print("Состояние:", status())

    # Убедимся, что Homing включён
    board.write(b"$$\n")
    settings = {}
    deadline = time.monotonic() + 5

    while time.monotonic() < deadline:
        line = board.readline().decode(
            errors="replace"
        ).strip()

        if line == "ok":
            break

        if line.startswith("$") and "=" in line:
            key, value = line.split("=", 1)
            settings[key] = value.split()[0]
    else:
        raise TimeoutError("Нет ответа на $$")

    if settings.get("$22") != "1":
        raise RuntimeError("Homing выключен: $22 != 1")

    current = status()
    if not current.startswith(("<Idle", "<Alarm")):
        raise RuntimeError("GRBL не готова: " + current)

    if "Lim:" not in current:
        raise RuntimeError("Нет данных о концевиках")

    limits = current.split("Lim:")[1][:3]
    if len(limits) != 3 or limits[1:] != "00":
        raise RuntimeError(
            "Концевик X или Y активен: " + limits
        )

    if limits[0] == "1":
        print("⚠️ Вход Z остаётся активным")

    if settings.get("$21") != "1":
        print("⚠️ Аппаратная защита отключена!")

    print("\nБудет выполнен один Homing X и Y.")
    print("Проверь фиксацию Z и аварийный останов.")

    answer = input("Для запуска введи YES: ")

    if answer == "YES":
        print("🏠 Поиск нуля X и Y...")
        command("$H", timeout=600)

        result = status()
        print("Конечное состояние:", result)

        if not result.startswith("<Idle"):
            raise RuntimeError("Homing не завершён")

        print("✅ Homing X и Y завершён!")
    else:
        print("Запуск отменён")
