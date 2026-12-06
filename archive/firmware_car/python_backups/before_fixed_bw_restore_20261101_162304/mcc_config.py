"""Shared baseline parameters for realtime, offline and autotune.

SF-MCCUKF bandwidth is estimated online in mcc_events; it has no KERN_BW
parameter. Autotune mutates its loaded module while evaluating trials and
prints selected constants to save here for subsequent program starts.
"""

SFKF_R_UWB = 232.494
SFKF_R_IMU_V = 13.3828
SFKF_R_IMU_THETA = 1.79745
SFKF_Q_XY = 0.00468731
SFKF_Q_V = 87.7577
SFKF_Q_THETA = 0.293497
UKF_R_UWB_BASE = 139.138
UKF_R_IMU_V = 17.2656
UKF_R_IMU_THETA = 1.00427
UKF_Q_XY = 0.000117245
UKF_Q_V = 8.88503
UKF_Q_THETA = 0.112354
UKF_ALPHA       = 1e-3
UKF_BETA        = 2.0
UKF_KAPPA       = 0.0
SFMCC_R_UWB = 12.2099
SFMCC_R_IMU_V = 0.327901
SFMCC_R_IMU_THETA = 0.100232
SFMCC_LAM_MIN = 0.851836
SFMCC_Q_XY = 0.00112796
SFMCC_Q_V = 0.404335
SFMCC_Q_THETA = 0.0183229
SFMCC_LAM_MAX = 0.916338
SFMCC_ALPHA     = 1e-3
SFMCC_BETA      = 2.0
SFMCC_KAPPA     = 0.0
MCC_KERN_BW = 1146.8
MCC_R_UWB = 999.356
MCC_LAM_MIN = 0.0125305
MCC_Q_XY = 0.0100091
MCC_LAM_MAX = 20.3877
MCC_ALPHA       = 1e-3
MCC_BETA        = 2.0
MCC_KAPPA       = 0.0
GUKF_ALPHA   = 1e-3
GUKF_BETA    = 2.0
GUKF_KAPPA   = 0.0
GUKF_Q_XY = 21.1681
GUKF_Q_V = 3.18574
GUKF_R_UWB = 90.0368
GUKF_GAUSS_SIGMA_SAMPLES = 30
GUKF_GAUSS_WIN_LEN = 10

# Empirical velocity reference supplied for the current vehicle/log.
# Use only for pre-calibration $IMU recordings; new firmware reports mm/s
# correctly at source, so all loaders default to a scale of 1.0.
REFERENCE_SPEED_MM_S = 146.0
LEGACY_REPORTED_SPEED_MM_S = 332.31
LEGACY_IMU_SPEED_SCALE = REFERENCE_SPEED_MM_S / LEGACY_REPORTED_SPEED_MM_S
DEFAULT_DRIVE_SPEED_M_S = REFERENCE_SPEED_MM_S / 1000.0
