"""GRBL 0.9j: one XY homing cycle followed by supervised, short XY moves.

IMPORTANT: This is a limited bench-test interface, not a safety-rated motion controller.
It never disables hard limits or unlocks alarms automatically.
"""

import math
import re
import time

import serial

PORT = "/dev/cu.usbmodemFX2348N1"
BAUD = 115200
SPEED_MM_MIN = 30.0
MAX_STEP_MM = 1.0       # Maximum change of each axis per command
MAX_FROM_HOME_MM = 5.0  # Temporary test window, measured away from the switch
MIN_FROM_HOME_MM = 0.5  # Never intentionally return to the switch position
HOMING_TIMEOUT = 600


def send(board, command, timeout=10):
    """Wait for GRBL acknowledgment; for G1 this does NOT mean motion ended."""
    print("→", command)
    board.write((command + "\n").encode("ascii"))
    board.flush()
    replies = []
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        line = board.readline().decode(errors="replace").strip()
        if not line:
            continue
        print("GRBL:", line)
        replies.append(line)
        if line.upper().startswith("ALARM") or line.startswith("error:"):
            raise RuntimeError(line)
        if line.startswith("Grbl "):
            raise RuntimeError("GRBL неожиданно перезапустилась")
        if line == "ok":
            return replies

    raise TimeoutError("Нет ответа на команду: " + command)


def status(board):
    board.write(b"?")
    board.flush()
    deadline = time.monotonic() + 3

    while time.monotonic() < deadline:
        line = board.readline().decode(errors="replace").strip()
        if line.startswith("<") and line.endswith(">"):
            return line
        if line.upper().startswith("ALARM:"):
            raise RuntimeError(line)
    raise TimeoutError("GRBL не вернула состояние")


def machine_position(report):
    match = re.search(r"MPos:([-+\d.]+),([-+\d.]+),([-+\d.]+)", report)
    if not match:
        raise RuntimeError("Не найдены машинные координаты MPos: " + report)
    return tuple(float(s) for s in match.groups())


def limit_bits(report):
    match = re.search(r"Lim:([01]{3})", report)
    if not match:
        raise RuntimeError("Нет Lim в отчёте; для GRBL 0.9j проверь $10=19")
    return match.group(1)  # Z, Y, X


def read_settings(board):
    replies = send(board, "$$", timeout=10)
    settings = {}
    for line in replies:
        if not line.startswith("$") or "=" not in line:
            continue
        key, text = line.split("=", 1)
        if key[1:].isdigit():
            settings[int(key[1:])] = float(text.split()[0])
    return settings


def check_before_homing(board):
    cfg = read_settings(board)
    if cfg.get(22) != 1:
        raise RuntimeError("Homing выключен ($22 != 1). Ничего не изменено.")
    if int(cfg.get(23, 0)) & 0b011 != 0b011:
        raise RuntimeError("Направления поиска X-/Y- не совпадают с $23.")
    if int(cfg.get(10, 0)) & 16 == 0:
        raise RuntimeError("В отчёте отключено поле Lim; требуется $10 с битом 16.")
    if cfg.get(20) != 0:
        print("⚠️ Soft limits включены. Проверяй корректность рабочего хода.")

    report = status(board)
    print("Состояние перед Homing:", report)
    z, y, x = limit_bits(report)
    if x == "1" or y == "1":
        raise RuntimeError("Концевик X или Y уже нажат. Запуск отменён.")
    if z == "1":
        print("⚠️ Вход Z активен (Lim:1..), причина пока не устранена.")
    if cfg.get(21) == 0:
        print("⚠️ $21=0: АППАРАТНАЯ ЗАЩИТА КОНЦЕВИКОВ ОТКЛЮЧЕНА.")
        print("   Только тест под наблюдением, с физической аварийной остановкой.")
    elif z == "1":
        raise RuntimeError("При $21=1 активен вход Z. Устрани причину до движения.")
    return cfg


def home_xy(board):
    print("\n🏠 Однократный Homing X и Y (команда $H)")
    send(board, "$H", timeout=HOMING_TIMEOUT)
    report = status(board)
    print("После Homing:", report)
    if not report.startswith("<Idle,"):
        raise RuntimeError("Homing не завершился состоянием Idle")
    z, y, x = limit_bits(report)
    if x == "1" or y == "1":
        raise RuntimeError("После Homing X или Y остаётся на концевике")
    return machine_position(report)[:2]


def move_relative(board, home, dx, dy):
    """Small incremental movement inside the temporary, near-home test area."""
    if (not math.isfinite(dx) or not math.isfinite(dy)
            or (abs(dx) < 1e-9 and abs(dy) < 1e-9)):
        raise ValueError("Нужно указать ненулевое конечное перемещение")
    if abs(dx) > MAX_STEP_MM or abs(dy) > MAX_STEP_MM:
        raise ValueError(f"Максимум {MAX_STEP_MM} мм по каждой оси за команду")

    before = status(board)
    if not before.startswith("<Idle,"):
        raise RuntimeError("Движение разрешено только при Idle: " + before)
    z, y, x = limit_bits(before)
    if x == "1" or y == "1":
        raise RuntimeError("Сработал концевик X или Y. Движение запрещено.")
    x_now, y_now, _ = machine_position(before)

    for axis, current, origin, delta in (
        ("X", x_now, home[0], dx),
        ("Y", y_now, home[1], dy),
    ):
        if abs(delta) < 1e-9:
            continue
        offset = current + delta - origin
        if not (MIN_FROM_HOME_MM - 1e-5 <= offset <= MAX_FROM_HOME_MM + 1e-5):
            raise ValueError(
                f"{axis}: выход за проверочный диапазон "
                f"от +{MIN_FROM_HOME_MM} до +{MAX_FROM_HOME_MM} мм от точки Homing"
            )

    # Explicit relative mode and millimeters in EVERY motion block.
    fields = []
    if abs(dx) > 1e-9:
        fields.append(f"X{dx:+.3f}")
    if abs(dy) > 1e-9:
        fields.append(f"Y{dy:+.3f}")
    send(board, f"G21 G91 G94 G1 {' '.join(fields)} F{SPEED_MM_MIN:g}")

    # GRBL 0.9: G4 P0.01 synchronizes with the planner; 'ok' for G1 alone
    # does not prove that the physical move has finished.
    expected_seconds = 60 * math.hypot(dx, dy) / SPEED_MM_MIN
    send(board, "G4 P0.01", timeout=max(20, expected_seconds + 20))

    after = status(board)
    print("Координаты:", after)
    if not after.startswith("<Idle,"):
        raise RuntimeError("После перемещения GRBL не в Idle")
    z, y, x = limit_bits(after)
    if x == "1" or y == "1":
        raise RuntimeError("Появился активный концевик X/Y. Останови испытание.")
    x_after, y_after, _ = machine_position(after)
    if abs(x_after - (x_now + dx)) > 0.05 or abs(y_after - (y_now + dy)) > 0.05:
        raise RuntimeError("Координаты GRBL не совпадают с ожидаемыми")


def main():
    print("ПРОВЕРКА: прошивка уже проверена для Homing X+Y без Z.")
    print("Физически закрепи Z и проверь аварийное отключение питания.")
    print("После Homing команды X+/Y+ должны вести от концевиков.")
    print("Это тестовый интерфейс: реальные размеры рабочего поля ещё не измерены.")

    with serial.Serial(PORT, BAUD, timeout=0.4) as board:
        time.sleep(2)
        board.reset_input_buffer()
        print("✅ Подключено к", PORT)
        check_before_homing(board)

        confirm = input(
            "X/Y свободны, есть не менее 5 мм хода от концевиков, "
            "есть физический аварийный останов? Введи YES: "
        ).strip()
        if confirm != "YES":
            print("Отменено до движения")
            return

        home = home_xy(board)
        print(f"✅ Homing завершён. MPos X={home[0]:.3f}, Y={home[1]:.3f}")
        print("\nКоманды: x 1 | y 1 | xy 0.5 0.5 | x -0.5 | pos | q")
        print(f"Скорость {SPEED_MM_MIN:g} мм/мин, максимум 1 мм за команду.")
        print("После Homing не допускаем возврата вплотную к концевику.")

        try:
            while True:
                raw = input("\nXY> ").strip().lower()
                if raw in ("q", "quit", "exit"):
                    break
                if raw == "pos":
                    print(status(board))
                    continue
                items = raw.split()
                try:
                    if len(items) == 2 and items[0] in ("x", "y"):
                        amount = float(items[1])
                        dx, dy = (amount, 0.0) if items[0] == "x" else (0.0, amount)
                    elif len(items) == 3 and items[0] == "xy":
                        dx, dy = float(items[1]), float(items[2])
                    else:
                        print("Формат: x 1, y 1, xy 0.5 0.5, pos или q")
                        continue
                    move_relative(board, home, dx, dy)
                except ValueError as exc:
                    print("❌ Команда отклонена:", exc)

            if status(board).startswith("<Idle,"):
                send(board, "G90")
            print("✅ Программа завершена")
        except (KeyboardInterrupt, TimeoutError):
            # GRBL real-time soft reset requests termination of current motion.
            # It is NOT a substitute for the physical emergency stop.
            board.write(b"\x18")
            board.flush()
            print("⛔ Отправлен сброс GRBL. Повтори Homing перед новым движением.")
            raise


if __name__ == "__main__":
    try:
        main()
    except serial.SerialException as exc:
        print("❌ USB-порт недоступен:", exc)
    except (RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
        print("❌ Остановка:", exc)
        print("Не возобновляй движение без проверки механизма и концевиков.")
