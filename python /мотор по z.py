"""GRBL 0.9j Z-axis bench test; NOT for contact with a person.

Requires pyserial: python3 -m pip install pyserial
Use with physical Z travel stop, no person or obstacle under marker,
and a hardware way to disconnect motor power immediately.
"""

import re
import time
import serial

PORT = "/dev/cu.usbmodemFX2348N1"
BAUD = 115200
JOG_MM = 5.0       # Перемещение Z на 1 мм
PROBE_MM = 0.5     # Тест датчика пока не меняем
FEED_MM_MIN = 10   # Скорость 10 мм/мин


class GRBL:
    def __init__(self, port):
        self.conn = serial.Serial(port, BAUD, timeout=0.25)
        time.sleep(2)  # Arduino may reset when the serial port opens
        self.conn.reset_input_buffer()
        print(f"Подключено: {port}")

    def close(self):
        if self.conn.is_open:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def send(self, cmd, timeout=12):
        print("→", cmd)
        self.conn.write((cmd + "\n").encode("ascii"))
        self.conn.flush()
        deadline = time.monotonic() + timeout
        lines = []
        while time.monotonic() < deadline:
            line = self.conn.readline().decode(errors="replace").strip()
            if not line:
                continue
            print("GRBL:", line)
            lines.append(line)
            if line.upper().startswith("ALARM") or line.startswith("error:"):
                raise RuntimeError(line)
            if line == "ok":
                return lines
        raise TimeoutError(f"Нет ответа на {cmd!r}")

    def status(self):
        self.conn.write(b"?")
        self.conn.flush()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            line = self.conn.readline().decode(errors="replace").strip()
            if line.startswith("<") and line.endswith(">"):
                return line
            if line.upper().startswith("ALARM:"):
                raise RuntimeError(line)
        raise TimeoutError("Нет ответа на запрос состояния")

    def require_idle(self):
        state = self.status()
        print("Состояние:", state)
        if not state.startswith("<Idle,"):
            raise RuntimeError("GRBL не в Idle. Никакого движения.")

    def settings(self):
        lines = self.send("$$")
        result = {}
        for line in lines:
            m = re.match(r"^\$(\d+)=([-+]?\d+(?:\.\d+)?)", line)
            if m:
                result[int(m.group(1))] = float(m.group(2))
        return result

    def motion(self, axis, delta_mm, feed):
        if axis != "Z" or abs(delta_mm) > JOG_MM + 1e-9:
            raise ValueError("Выход за тестовые ограничения")
        self.require_idle()
        self.send(f"G21 G91 G94 G1 Z{delta_mm:+.3f} F{feed:.1f}")
        self.send("G4 P0.01", timeout=20)  # synchronize queued motion
        self.require_idle()

    def probe(self, delta_mm, feed):
        if abs(delta_mm) > PROBE_MM + 1e-9:
            raise ValueError("Выход за тестовые ограничения")
        self.require_idle()
        self.send(f"G21 G91 G94 G38.3 Z{delta_mm:+.3f} F{feed:.1f}", timeout=20)
        self.send("G4 P0.01", timeout=20)
        self.require_idle()
        response = self.send("$#")
        result = [line for line in response if line.startswith("[PRB:")]
        if not result:
            raise RuntimeError("GRBL не вернула PRB")
        print("Результат:", result[-1])
        if result[-1].endswith(":1]"):
            print("Probe зарегистрирован. Это НЕ доказательство касания кончика маркера.")
        else:
            print("Probe не сработал. Достигнут предел пробного хода; дальше НЕ опускать.")


def main():
    print("СТЕНДОВЫЙ ТЕСТ Z: без руки человека и без автоматического контакта")
    print("Установи физический ограничитель хода, обеспечь свободный зазор")
    print("и возможность немедленно отключить питание двигателей.")
    print("После предыдущих тестов с отключёнными моторами координаты недостоверны.")
    if input("Подтверди стендовую проверку словом STEND: ").strip() != "STEND":
        print("Отменено")
        return

    with GRBL(PORT) as grbl:
        settings = grbl.settings()
        current = grbl.status()
        print("Состояние при подключении:", current)
        if current.startswith("<Alarm,"):
            print("GRBL заблокирована. Никакой автоматической разблокировки $X.")
            print("Если это штатная блокировка после USB-перезапуска, можно выполнить ранее проверенный Homing X/Y.")
            print("Внимание: $H физически ДВИГАЕТ X и Y; сначала подключи питание моторов, закрепи Z")
            print("и проверь свободный ход, концевики и физический аварийный останов.")
            if settings.get(22) != 1.0 or input("Для одного Homing X/Y введи HOME: ").strip() != "HOME":
                raise RuntimeError("Состояние Alarm: тест Z отменён")
            grbl.send("$H", timeout=300)
        grbl.require_idle()
        if settings.get(6) != 1.0:
            raise RuntimeError("Ожидалось $6=1 для активного HIGH датчика TTP223")
        if settings.get(21) != 1.0:
            print("⚠️ $21=0: аппаратные концевики отключены. Только стендовый тест")
        print("Режим: 1 — один короткий шаг Z, 2 — одно ограниченное зондирование")
        mode = input("Выбери 1 или 2: ").strip()
        if mode not in ("1", "2"):
            print("Отменено")
            return
        print("Знак движения Z индивидуален для твоего механизма.")
        direction = input("Направление (+ или -), только при наличии зазора: ").strip()
        if direction not in ("+", "-"):
            print("Отменено")
            return
        signed = 1 if direction == "+" else -1
        if input("Подтверждаю свободный ход и готовность к остановке (YES): ").strip() != "YES":
            print("Отменено")
            return
        try:
            if mode == "1":
                grbl.motion("Z", signed * JOG_MM, FEED_MM_MIN)
                print("Команда выполнена. Визуально проверь направление и реальное смещение")
            else:
                print("Датчик должен быть отпущен ДО запуска движения")
                print("Тестируй касание датчика только вдали от механизма")
                grbl.probe(signed * PROBE_MM, FEED_MM_MIN)
        except KeyboardInterrupt:
            # Real-time feed hold; this is NOT a hardware emergency stop.
            grbl.conn.write(b"!")
            grbl.conn.flush()
            print("Послана команда Feed Hold (!). Используй физический аварийный останов при необходимости.")
            raise
        finally:
            # Return to absolute mode where possible; never attempt recovery movement.
            try:
                state = grbl.status()
                if state.startswith("<Idle,"):
                    grbl.send("G90")
            except (RuntimeError, TimeoutError, serial.SerialException):
                pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПрерывание. При необходимости физически отключи питание двигателей.")
    except (serial.SerialException, RuntimeError, TimeoutError, ValueError) as exc:
        print("ОШИБКА:", exc)
        print("Движение не продолжать до выяснения причины")
