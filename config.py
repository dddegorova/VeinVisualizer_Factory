
from pathlib import Path

PROJECT = Path.home() / "vein_project"

#ардуинка

PORT = "/dev/ttyACM0"
BAUD_RATE = 115200

# параметры рабочей области

WORK_X = 35.0
WORK_Y = 160.0

# Величина сдвига по z пока под вопросом. Эта константа зашита здесь, менять можно её (если меняешь не забывай нажать ctrl+s)
Z_SHIFT_MM = 10.0

# направление движения по z, пока не определились со знаком

Z_DIRECTION = None

# скорости движения двигателей (мм/мин)

XY_FEED = 120.0
Z_FEED = 30.0

# сколько максимум ждём завершения хоуминга (в секундах)

HOMING_TIMEOUT = 600

# камера, будь она неладна еклмн

CAMERA_WIDTH = 1296
CAMERA_HEIGHT = 972
CAPTURE_SECONDS = 40 # время пока камера демонстрирует видеопоток
# (есть возможность поправить положение руки, увидеть выделение в риал тайм, так сказать)

# файлы

MODEL_PATH = PROJECT / "vein_unet.onnx"

CALIBRATION_PATH = (
    PROJECT / "calibration_data/homography.npz"
)

TARGET_SCRIPT = PROJECT / "vein_targeting.py"

TARGET_DIR = PROJECT / "output/targets"


#настройки грбл

GRBL_SETTINGS = {
    "$5": 1,
    "$20": 0,
    "$21": 0,
    "$22": 1,
    "$23": 7,
    "$24": 10,
    "$25": 60,
    "$26": 250,
    "$27": 2,
    "$100": 250,
    "$101": 250,
}
