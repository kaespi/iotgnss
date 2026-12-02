import numpy as np
from numpy.typing import NDArray


GPS_L1_FREQUENCY = 1.57542e9
GPS_CA_CHIP_RATE = 1.023e6
GPS_CA_CODE_LENGTH = 1023
GPS_CA_CODE_PERIOD = GPS_CA_CODE_LENGTH / GPS_CA_CHIP_RATE
TRACKING_CORRELATION_DURATION = 0.02
DOPPLER_PREINTEGRATION_DURATION = 0.0001

CODE_TAP_OFFSETS: NDArray[np.int16] = np.arange(-10, 11, dtype=np.int16)
DOPPLER_OFFSETS: NDArray[np.float32] = np.arange(
    -100.0, 100.1, 5.0, dtype=np.float32
)
NOISE_TAP_OFFSETS: NDArray[np.int32] = np.array(
    [-512, -256, -128, -64, 64, 128, 256, 512],
    dtype=np.int32,
)
MAXIMUM_TRACKING_TAP = int(
    max(np.max(np.abs(CODE_TAP_OFFSETS)), np.max(np.abs(NOISE_TAP_OFFSETS)))
)
