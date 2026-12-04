
import serial
import time
import re
import math

from config import (
    PORT,
    BAUD_RATE,
    XY_FEED,
    HOMING_TIMEOUT
)


class GRBLController:

    def __init__(self):
        self.board = None
        self.homed = False

    # подключаемся к ардуинке

    def connect(self):

        self.board = serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=0.2,
            write_timeout=2
        )

        time.sleep(2)

        self.board.reset_input_buffer()

        print("Arduino подключена:", PORT)

    # отправляем команду и ждём ответа от грбл

    def send_command(self, command, timeout=10):

        print("Отправлено:", command)

        self.board.write(
            (command + "\n").encode("ascii")
        )

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            line = self.board.readline().decode(
                errors="replace"
            ).strip()

            if not line:
                continue

            print("GRBL:", line)

            if line == "ok":
                return

            if line.lower().startswith(
                ("alarm", "error")
            ):
                self.homed = False
                raise RuntimeError(line)

        self.homed = False

        raise TimeoutError(
            f"Нет ответа на команду {command}"
        )

    # узнаём, что сейчас происходит с двигателями

    def get_status(self):

        self.board.write(b"?")

        deadline = time.monotonic() + 3

        while time.monotonic() < deadline:

            line = self.board.readline().decode(
                errors="replace"
            ).strip()

            if line.startswith("<") and line.endswith(">"):
                return line

        raise TimeoutError("GRBL не отвечает")

    def get_state(self):

        status = self.get_status()

        state = re.split(
            r"[,|]",
            status[1:-1],
            maxsplit=1
        )[0]

        return state.split(":")[0]

    # текущие машинные координаты x, y, z

    def get_position(self):

        status = self.get_status()

        match = re.search(
            r"MPos:([-+]?\d+(?:\.\d+)?),"
            r"([-+]?\d+(?:\.\d+)?),"
            r"([-+]?\d+(?:\.\d+)?)",
            status
        )

        if match is None:
            raise RuntimeError("Нет машинных координат")

        return tuple(
            float(value)
            for value in match.groups()
        )

    # ждём пока двигатели закончат движение
    # ok от грбл ещё не означает, что двигатели доехали

    def wait_until_idle(self, timeout=600):

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            state = self.get_state()

            if state == "Idle":
                return

            if state in ("Alarm", "Door", "Hold"):

                self.homed = False

                raise RuntimeError(
                    f"Движение остановлено: {state}"
                )

            time.sleep(0.2)

        self.homed = False

        raise TimeoutError("Двигатели не закончили движение")

    # хоуминг, используем настройки самой ардуинки
    # настройки прошивки здесь не меняем

    def homing(self):

        self.homed = False

        state = self.get_state()

        if state not in ("Idle", "Alarm"):
            raise RuntimeError(
                f"Хоуминг невозможен: {state}"
            )

        print("Начинаем хоуминг")

        self.send_command(
            "$H",
            timeout=HOMING_TIMEOUT
        )

        self.wait_until_idle()

        self.homed = True

        print("Хоуминг завершён")
        print("Координаты:", self.get_position())

    # небольшое контрольное перемещение по x и y
    # координаты задаются относительно текущего положения

    def bench_move_xy(self, dx, dy):

        if not self.homed:
            raise RuntimeError("Сначала нужен хоуминг")

        if self.get_state() != "Idle":
            raise RuntimeError("GRBL не готов")

        if not all(map(math.isfinite, (dx, dy))):
            raise ValueError("Некорректные координаты")

        if abs(dx) > 2 or abs(dy) > 2:
            raise ValueError(
                "Контрольный сдвиг не более 2 мм"
            )

        # миллиметры и относительные координаты

        self.send_command("G21 G91 G94")

        self.send_command(
            f"G1 X{dx:.3f} Y{dy:.3f} F{XY_FEED}"
        )

        self.wait_until_idle()

        # возвращаемся к абсолютным координатам

        self.send_command("G90")

        print("Двигатели доехали")
        print("Координаты:", self.get_position())

    # приостановка движения, если что-то пошло не так
    # это программная пауза, не аварийное отключение питания

    def stop(self):

        self.homed = False

        if self.board is not None:
            self.board.write(b"!")

    # отключаемся от ардуинки

    def close(self):

        if self.board is not None:

            self.board.close()
            self.board = None

        self.homed = False

        print("Соединение закрыто")
