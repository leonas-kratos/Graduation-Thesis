#include "project/sensor/imu.h"
#include "project/icm20948.h"
#include "cmsis_os2.h"

#include <math.h>

volatile uint8_t g_imu_detected_addr = 0;
volatile HAL_StatusTypeDef g_imu_init_status = HAL_ERROR;
static double g_gyro_z_bias = 0.0;

static int16_t g_mag_min[3] = { INT16_MAX, INT16_MAX, INT16_MAX };
static int16_t g_mag_max[3] = { INT16_MIN, INT16_MIN, INT16_MIN };
static double g_mag_offset[3] = { 0 };
static double g_mag_scale[3] = { 1, 1, 1 };
static double g_mag_scale_avg = 1;

static void I2C_BusClear(void) {
    GPIO_InitTypeDef GPIO_InitStruct = {0};
    __HAL_RCC_GPIOB_CLK_ENABLE();
    GPIO_InitStruct.Pin = GPIO_PIN_8 | GPIO_PIN_9;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_OD;
    GPIO_InitStruct.Pull = GPIO_PULLUP;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8 | GPIO_PIN_9, GPIO_PIN_SET);
    HAL_Delay(5);

    for (int i = 0; i < 16; i++) {
        HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8, GPIO_PIN_RESET);
        for (volatile int d = 0; d < 120; d++);
        HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8, GPIO_PIN_SET);
        for (volatile int d = 0; d < 120; d++);
    }

    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_9, GPIO_PIN_RESET);
    for (volatile int d = 0; d < 120; d++);
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8, GPIO_PIN_SET);
    for (volatile int d = 0; d < 120; d++);
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_9, GPIO_PIN_SET);
    HAL_Delay(5);

    GPIO_InitStruct.Pin = GPIO_PIN_8 | GPIO_PIN_9;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_OD;
    GPIO_InitStruct.Pull = GPIO_PULLUP;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    GPIO_InitStruct.Alternate = GPIO_AF4_I2C1;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);
}

static void RecoverI2C(void) {
    if (HAL_I2C_GetError(&hi2c1) != HAL_I2C_ERROR_NONE || hi2c1.State != HAL_I2C_STATE_READY) {
        HAL_I2C_DeInit(&hi2c1);
        HAL_I2C_Init(&hi2c1);
    }
}

static void GetCalibratedMag(ICM20948_int16_vector3 raw, double out[3]);

void Sensor_Imu_Init(void) {
    I2C_BusClear();
    HAL_I2C_DeInit(&hi2c1);
    HAL_I2C_Init(&hi2c1);
    HAL_Delay(20);

    g_imu_init_status = ICM20948_Init(&hi2c1, ICM20948_SDO_LOW);
    if (g_imu_init_status != HAL_OK) {
        g_imu_init_status = ICM20948_Init(&hi2c1, ICM20948_SDO_HIGH);
    }

    if (g_imu_init_status == HAL_OK) {
        ICM20948_Wake();
        ICM20948_WriteRegister(&ICM20948_REG_ACCEL_CONFIG_1, ICM20948_ACCEL_DLPFCFG_4);
        ICM20948_WriteRegister(
            &ICM20948_REG_GYRO_CONFIG_1,
            ICM20948_GYRO_FS_SEL_500 | ICM20948_GYRO_DLPFCFG_4
        );
        ICM20948_WriteGyroOffsetRegisters(&(ICM20948_int16_vector3){ -54, 32, 7 });
        AK09916_Init(AK09916_CNTL2_CONT_MEASURE_2);
    }
}

bool Sensor_Imu_IsReady(void) {
    return (g_imu_init_status == HAL_OK);
}

void Sensor_Imu_CalibrateGyro(void) {
    if (g_imu_init_status != HAL_OK) return;
    const double scale = 1.0 / (INT16_MAX / (500.0 * 2.0 * M_PI / 360.0));
    double sum = 0.0;
    int count = 0;
    for (int i = 0; i < 50; i++) {
        ICM20948_int16_vector3 raw = { 0 };
        if (ICM20948_ReadGyroRegisters(&raw) == HAL_OK) {
            sum += (double)raw.z * scale;
            count++;
        }
        osDelay(10);
    }
    if (count > 0) {
        g_gyro_z_bias = sum / (double)count;
    }
}

double Sensor_Imu_GetGyroZ(void) {
    const double scale = 1.0 / (INT16_MAX / (500.0 * 2.0 * M_PI / 360.0));
    ICM20948_int16_vector3 raw = { 0 };
    if (g_imu_init_status == HAL_OK) {
        if (ICM20948_ReadGyroRegisters(&raw) != HAL_OK) {
            RecoverI2C();
        }
    }
    double gz = (raw.z * scale) - g_gyro_z_bias;
    if (fabs(gz) < 0.005) {
        gz = 0.0;
    }
    return gz;
}

geometry_msgs__msg__Vector3 Sensor_Imu_GetAccel(void) {
    const double scale = 1.0 / (INT16_MAX / 2.0) * 9.80665;
    ICM20948_int16_vector3 raw = { 0 };
    if (g_imu_init_status == HAL_OK) {
        if (ICM20948_ReadAccelRegisters(&raw) != HAL_OK) {
            RecoverI2C();
        }
    }
    return (geometry_msgs__msg__Vector3){
        -raw.x * scale,
        -raw.y * scale,
        raw.z * scale,
    };
}

geometry_msgs__msg__Vector3 Sensor_Imu_GetGyro(void) {
    const double scale = 1.0 / (INT16_MAX / (500.0 * 2.0 * M_PI / 360.0));
    ICM20948_int16_vector3 raw = { 0 };
    if (g_imu_init_status == HAL_OK) {
        if (ICM20948_ReadGyroRegisters(&raw) != HAL_OK) {
            RecoverI2C();
        }
    }
    return (geometry_msgs__msg__Vector3){
        raw.x * scale,
        raw.y * scale,
        raw.z * scale,
    };
}

geometry_msgs__msg__Vector3 Sensor_Imu_GetMag(void) {
    const double scale = 1.0 / (INT16_MAX / 4900e-0);
    ICM20948_int16_vector3 raw = { 0 };
    if (g_imu_init_status == HAL_OK) {
        if (ICM20948_ReadMagRegisters(&raw) != HAL_OK) {
            RecoverI2C();
        }
    }
    double raw_calib[3] = { 0 };
    GetCalibratedMag(raw, raw_calib);
    return (geometry_msgs__msg__Vector3){
        raw_calib[0] * scale,
        raw_calib[1] * scale,
        raw.z * scale,
    };
}

static void GetCalibratedMag(const ICM20948_int16_vector3 raw, double out[3]) {
    const int16_t r[2] = { raw.x, raw.y };
    bool need_calib = false;
    for (uint8_t i = 0; i < 2; i++) {
        if (r[i] < g_mag_min[i]) {
            g_mag_min[i] = r[i];
            need_calib = true;
        }
        if (r[i] > g_mag_max[i]) {
            g_mag_max[i] = r[i];
            need_calib = true;
        }
    }
    if (need_calib) {
        g_mag_scale_avg = 0;
        for (uint8_t i = 0; i < 2; i++) {
            g_mag_offset[i] = g_mag_max[i] / 2.0 + g_mag_min[i] / 2.0;
            g_mag_scale[i] = g_mag_max[i] / 2.0 - g_mag_min[i] / 2.0;
            g_mag_scale_avg += g_mag_scale[i];
        }
        g_mag_scale_avg /= 2.0;
    }
    for (uint8_t i = 0; i < 2; i++) {
        out[i] = (r[i] - g_mag_offset[i]) / g_mag_scale[i] * g_mag_scale_avg;
    }
}
