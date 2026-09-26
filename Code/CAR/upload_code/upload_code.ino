#include <Arduino.h>
#include <Wire.h>

// ==== Pin mapping ====
#define ENC_L_A PA6
#define ENC_L_B PA7
#define ENC_R_A PA1
#define ENC_R_B PA0
#define PWMA PA8
#define AIN1 PB10
#define AIN2 PB11
#define PWMB PA9
#define BIN1 PB12
#define BIN2 PB13
#define LED_PIN PC13

// ============================================================
//  IMUPLUS yaw zero
// ============================================================
#define STARTUP_MAP_HEADING_DEG 0.0f
#define GYRO_Z_SIGN             1.0f

// ============================================================
//  BNO055
// ============================================================
#define BNO_CHIP_ID_REG   0x00
#define BNO_CHIP_ID_VAL   0xA0
#define BNO_OPR_MODE      0x3D
#define BNO_PWR_MODE      0x3E
#define BNO_SYS_TRIGGER   0x3F
#define BNO_UNIT_SEL      0x3B
#define BNO_MODE_CONFIG   0x00
#define BNO_MODE_IMUPLUS  0x08

uint8_t BNO_ADDR = 0x28;
float headingZeroRaw = 0.0f;

// ============================================================
//  Trạng thái xe
//  MODE_RUN  : chạy tự động theo lộ trình trong loop
//  MODE_STOP : dừng hoàn toàn
// ============================================================
enum RobotMode { MODE_RUN, MODE_STOP };
volatile RobotMode robotMode = MODE_STOP;

// ============================================================
//  CẤU HÌNH LỘ TRÌNH HÌNH CHỮ NHẬT (QUAY TRÁI)
// ============================================================
// 1. Quãng đường đi thẳng ban đầu (cạnh 1 & cạnh 3 - mm)
float TARGET_DIST_STRAIGHT_MM = 1000.0f;  // <--- SỬA QUÃNG ĐI THẲNG TẠI ĐÂY (VD: 1000.0f...)

// 2. Quãng đường sau khi quay (cạnh 2 & cạnh 4 - mm)
float TARGET_DIST_AFTER_TURN_MM = 600.0f; // <--- SỬA QUÃNG SAU KHI QUAY TẠI ĐÂY (VD: 600.0f...)

// Biến theo dõi cạnh hiện tại trong hình chữ nhật (0: cạnh 1, 1: cạnh 2, 2: cạnh 3, 3: cạnh 4)
volatile uint8_t rectSide = 0;

// Góc quay trái mỗi lần (độ)
const float TARGET_TURN_DEG = 90.0f; // Quay trái 90 độ

// Chế độ lặp trong loop():
// true  : lặp lại liên tục (chạy hết hình chữ nhật -> lặp lại hình chữ nhật tiếp theo)
// false : chạy đúng 1 chu trình hình chữ nhật (4 cạnh, 4 lần quay trái) rồi dừng hẳn và báo $ROBOT,DONE
const bool ENABLE_CONTINUOUS_LOOP = false;

// Thời gian tạm dừng giữa các chuyển động (ms) để triệt tiêu quán tính
const unsigned long PAUSE_BETWEEN_STATES_MS = 400;

// Các trạng thái điều hướng trong loop
enum NavState {
    NAV_DRIVE_STRAIGHT,        // Đi thẳng đủ quãng đường cạnh hiện tại
    NAV_PAUSE_AFTER_STRAIGHT,  // Dừng ổn định sau khi đi thẳng
    NAV_TURN_LEFT,             // Quay trái 90 độ
    NAV_PAUSE_AFTER_TURN,      // Dừng ổn định sau khi quay
    NAV_DONE                   // Hoàn thành (khi không lặp)
};
volatile NavState navState = NAV_DRIVE_STRAIGHT;
float targetHeading = 0.0f;    // Hướng mục tiêu hiện tại (độ)

// Thông số quay góc tại chỗ
const int   TURN_PWM_MAX       = 75;    // Tốc độ quay tối đa
const int   TURN_PWM_MIN       = 48;    // Tốc độ quay tối thiểu thắng ma sát sàn
const float KP_TURN            = 1.5f;  // Hệ số P cho quay góc
const float TURN_TOLERANCE_DEG = 1.8f;  // Ngưỡng sai số góc coi như quay xong (độ)

// PWM hiện tại do Pi ghi đè (−255…255).  −999 = chưa có lệnh từ Pi
volatile int overridePwmL = -999;
volatile int overridePwmR = -999;

volatile long    encLeft    = 0;
volatile long    encRight   = 0;
volatile uint8_t lastLeftA  = 0;
volatile uint8_t lastRightA = 0;

const float leftPPR   = 755.0f;
const float rightPPR  = 755.0f;
const float wheelCirc = 2.0f * 3.1416f * 32.5f;
const float WHEEL_BASE_MM = 145.0f; // Khoảng cách giữa 2 bánh xe (mm)

// PWM đi thẳng mặc định (khi không có override)
const int BASE_PWM = 60;
// Khởi động mềm: tăng tốc từ từ tránh giật và trượt bánh
const float START_PWM_MIN = 15.0f;        // Bắt đầu từ 15 (rất êm, 2 bánh cùng lăn đều)
const float ACCEL_RAMP_MS = 1200.0f;      // Thời gian tăng tốc từ 15 lên BASE_PWM (1200ms)
volatile unsigned long straightStartMs = 0;

// Hệ số điều khiển đi thẳng
float KP_HEADING = 3.8f;
float K_ENC_DIFF = 0.20f;

// Chu kỳ điều khiển (ms)
const unsigned long STRAIGHT_INTERVAL_MS = 20;

// Biến điều khiển chu kỳ và encoder
unsigned long lastControlMs = 0;
long prevEncL = 0;
long prevEncR = 0;
unsigned long pauseStartMs = 0;

// Encoder mốc khi bắt đầu đi thẳng
volatile long startEncL = 0;
volatile long startEncR = 0;
volatile float encDiffOffset = 0.0f;

// Trim bù vận tốc bánh (điều khiển bù lệch trực tiếp qua bàn phím)
volatile int trimPwmL = 0;
volatile int trimPwmR = 0;

// Chu kỳ gửi $IMU lên Pi (ms)
const unsigned long IMU_INTERVAL_MS = 50;

unsigned long lastDriveMs = 0;

// ============================================================
//  BNO055 helpers
// ============================================================
bool bnoWrite(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(BNO_ADDR);
    Wire.write(reg); Wire.write(val);
    return Wire.endTransmission(true) == 0;
}

bool bnoRead(uint8_t reg, uint8_t len, uint8_t *buf) {
    Wire.beginTransmission(BNO_ADDR);
    Wire.write(reg);
    if (Wire.endTransmission(true) != 0) return false;
    uint8_t got = Wire.requestFrom(BNO_ADDR, len);
    if (got < len) return false;
    for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
    return true;
}

static inline int16_t to16(uint8_t lo, uint8_t hi) {
    return (int16_t)((uint16_t)(hi << 8) | lo);
}

static inline float wrap180(float d) {
    while (d >= 180.0f)  d -= 360.0f;
    while (d < -180.0f) d += 360.0f;
    return d;
}

// ============================================================
//  Bộ lọc Kalman 1D kết hợp Encoder (Yaw Rate) + BNO055 (Heading)
// ============================================================
struct KalmanFilter {
    float angle;      // Góc hướng ước lượng (deg)
    float bias;       // Trôi góc / bias vận tốc (deg/s)
    float P[2][2];    // Ma trận hiệp phương sai sai số
    float Q_angle;    // Nhiễu quá trình dự đoán (Encoder)
    float Q_bias;     // Nhiễu quá trình bias
    float R_measure;  // Nhiễu đo lường cảm biến (BNO055)

    void init(float initAngle = 0.0f) {
        angle = initAngle;
        bias  = 0.0f;
        P[0][0] = 1.0f; P[0][1] = 0.0f;
        P[1][0] = 0.0f; P[1][1] = 1.0f;
        Q_angle   = 0.001f;
        Q_bias    = 0.003f;
        R_measure = 0.05f;
    }

    float update(float newAngleBNO, float rateEnc, float dt) {
        // 1. Dự đoán trạng thái dựa trên tốc độ quay từ Encoder
        float rate = rateEnc - bias;
        angle += dt * rate;

        // Dự đoán hiệp phương sai
        P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
        P[0][1] -= dt * P[1][1];
        P[1][0] -= dt * P[1][1];
        P[1][1] += Q_bias * dt;

        // 2. Cập nhật đo lường từ BNO055
        float y = wrap180(newAngleBNO - angle);
        float S = P[0][0] + R_measure;
        float K0 = P[0][0] / S;
        float K1 = P[1][0] / S;

        angle = wrap180(angle + K0 * y);
        bias += K1 * y;

        float P00_temp = P[0][0];
        float P01_temp = P[0][1];

        P[0][0] -= K0 * P00_temp;
        P[0][1] -= K0 * P01_temp;
        P[1][0] -= K1 * P00_temp;
        P[1][1] -= K1 * P01_temp;

        return angle;
    }
};

KalmanFilter kfHeading;

float readHeadingRaw() {
    uint8_t e[2];
    if (!bnoRead(0x1A, 2, e)) return 0.0f;
    float d = to16(e[0], e[1]) / 16.0f + 180.0f;
    while (d <    0.0f) d += 360.0f;
    while (d >= 360.0f) d -= 360.0f;
    return d;
}

float readHeadingMap() {
    return wrap180(readHeadingRaw() - headingZeroRaw + STARTUP_MAP_HEADING_DEG);
}

// ============================================================
//  Gửi gói $IMU lên Pi
//  Định dạng: $IMU,<v_mm_s>,<heading_deg>
//  heading chỉ để Pi đọc/log, STM32 không dùng để điều khiển
// ============================================================
void sendIMUPacket() {
    long cL, cR;
    noInterrupts(); cL = encLeft; cR = encRight; interrupts();

    static long prevL = 0, prevR = 0;
    static unsigned long prevMs = 0;
    unsigned long nowMs = millis();
    float dt = (nowMs - prevMs) / 1000.0f;
    if (dt < 1e-4f) dt = 1e-4f;

    float distL  = ((cL - prevL) / leftPPR)  * wheelCirc;
    float distR  = ((cR - prevR) / rightPPR) * wheelCirc;
    float v_mm_s = (distL + distR) / (2.0f * dt);
    prevL = cL; prevR = cR; prevMs = nowMs;

    Serial.print("$IMU,");
    Serial.print(v_mm_s, 2);
    Serial.print(",");
    Serial.println(readHeadingMap(), 2);
}

// ============================================================
//  Motor
// ============================================================
void setupPWM() {
    pinMode(AIN1,OUTPUT); pinMode(AIN2,OUTPUT); pinMode(PWMA,OUTPUT);
    pinMode(BIN1,OUTPUT); pinMode(BIN2,OUTPUT); pinMode(PWMB,OUTPUT);
    analogWrite(PWMA,0);  analogWrite(PWMB,0);
}

void setWheelPWM(int pwmLeft, int pwmRight) {
    if (pwmLeft  >= 0) { digitalWrite(AIN1,LOW);  digitalWrite(AIN2,HIGH); analogWrite(PWMA, pwmLeft);  }
    else               { digitalWrite(AIN1,HIGH); digitalWrite(AIN2,LOW);  analogWrite(PWMA,-pwmLeft);  }
    if (pwmRight >= 0) { digitalWrite(BIN1,LOW);  digitalWrite(BIN2,HIGH); analogWrite(PWMB, pwmRight); }
    else               { digitalWrite(BIN1,HIGH); digitalWrite(BIN2,LOW);  analogWrite(PWMB,-pwmRight); }
}

// ============================================================
//  BNO055 init
// ============================================================
bool bnoInit() {
    uint8_t candidates[] = {0x28, 0x29};
    bool found = false;
    for (int i = 0; i < 2; i++) {
        Wire.beginTransmission(candidates[i]);
        if (Wire.endTransmission(true) == 0) {
            BNO_ADDR = candidates[i]; found = true;
            Serial.print(">>> BNO055 tai: 0x"); Serial.println(BNO_ADDR, HEX); break;
        }
    }
    if (!found) { Serial.println("!!! KHONG TIM THAY BNO055!"); return false; }
    uint8_t chipId = 0;
    for (int i = 0; i < 10; i++) {
        if (bnoRead(BNO_CHIP_ID_REG, 1, &chipId)) break; delay(100);
    }
    if (chipId != BNO_CHIP_ID_VAL) return false;
    bnoWrite(BNO_OPR_MODE, BNO_MODE_CONFIG); delay(25);
    bnoWrite(BNO_PWR_MODE, 0x00);            delay(10);
    bnoWrite(BNO_UNIT_SEL, 0x00);            delay(10);
    bnoWrite(BNO_SYS_TRIGGER, 0x00);         delay(10);
    bnoWrite(BNO_OPR_MODE, BNO_MODE_IMUPLUS); delay(700);
    Serial.println(">>> BNO055 IMUPLUS OK");
    return true;
}

// ============================================================
//  Encoder ISR
// ============================================================
void isr_leftA() {
    uint8_t a = digitalRead(ENC_L_A), b = digitalRead(ENC_L_B);
    if (a != lastLeftA) { if (a == b) encLeft++; else encLeft--; lastLeftA = a; }
}
void isr_rightA() {
    uint8_t a = digitalRead(ENC_R_A), b = digitalRead(ENC_R_B);
    if (a != lastRightA) { if (a == b) encRight++; else encRight--; lastRightA = a; }
}

// ============================================================
//  Nhận lệnh từ Pi
//
//  CMD,START          → bắt đầu đi thẳng liên tục
//  CMD,STOP           → dừng xe hoàn toàn
//  CMD,IR,LEFT        → IR trái chạm line → quay phải (override PWM)
//  CMD,IR,RIGHT       → IR phải chạm line → quay trái (override PWM)
//  CMD,IR,CLEAR       → cả 2 IR về 0 → huỷ override, về BASE_PWM thẳng
//  CMD,DRIVE,<L>,<R>  → Pi ghi đè PWM 2 bánh trực tiếp (−255…255)
//  CMD,CLEAR          → huỷ override bất kỳ, về BASE_PWM thẳng
// ============================================================
#define CMD_BUF_SIZE 64
char    cmdBuf[CMD_BUF_SIZE];
uint8_t cmdBufIdx = 0;

void processPiCommand(const char* cmd) {
    char buf[CMD_BUF_SIZE];
    strncpy(buf, cmd, CMD_BUF_SIZE - 1);
    buf[CMD_BUF_SIZE - 1] = '\0';

    char* tok  = strtok(buf, ",");
    if (!tok || strcmp(tok, "CMD") != 0) return;
    char* name = strtok(NULL, ",");
    if (!name) return;

    if (strcmp(name, "START") == 0) {
        // 1. Dừng motor ngay lập tức
        setWheelPWM(0, 0);
        overridePwmL = -999;
        overridePwmR = -999;
        delay(150); // Chờ xe hoàn toàn đứng yên tĩnh trên sàn

        // 2. Hiệu chỉnh IMU: Lấy trung bình 5 mẫu để SET GÓC 0 ĐỘ CHÍNH XÁC TẠI ĐÂY
        float sumHeading = 0.0f;
        for (int i = 0; i < 5; i++) {
            sumHeading += readHeadingRaw();
            delay(20);
        }
        headingZeroRaw = sumHeading / 5.0f;
        targetHeading = 0.0f;

        // 3. Khởi tạo lại Kalman Filter với góc 0.0 độ
        kfHeading.init(0.0f);

        // 4. Reset mốc Encoder
        noInterrupts();
        startEncL = encLeft;
        startEncR = encRight;
        prevEncL  = encLeft;
        prevEncR  = encRight;
        interrupts();

        // 5. Đồng bộ thời gian điều khiển để không bị vọt dt
        lastControlMs   = millis();
        straightStartMs = millis();

        // 6. Chuyển trạng thái chạy hình chữ nhật (bắt đầu từ cạnh 0)
        rectSide = 0;
        trimPwmL = 0;
        trimPwmR = 0;
        encDiffOffset = 0.0f;
        navState  = NAV_DRIVE_STRAIGHT;
        robotMode = MODE_RUN;
        Serial.print(">>> CMD,START: Chay HINH CHU NHAT (Thang=");
        Serial.print(TARGET_DIST_STRAIGHT_MM, 0);
        Serial.print("mm, Sau quay=");
        Serial.print(TARGET_DIST_AFTER_TURN_MM, 0);
        Serial.println("mm, re trai 90 do)!");
        return;
    }

    if (strcmp(name, "STOP") == 0) {
        robotMode = MODE_STOP;
        setWheelPWM(0, 0);
        trimPwmL = 0;
        trimPwmR = 0;
        encDiffOffset = 0.0f;
        Serial.println(">>> CMD,STOP: Dung xe!");
        return;
    }

    // CMD,TRIM,<pwmL>,<pwmR> -> bù vận tốc 2 bánh chống lệch trực tiếp từ bàn phím Pi
    if (strcmp(name, "TRIM") == 0) {
        char* sL = strtok(NULL, ",");
        char* sR = strtok(NULL, ",");
        if (sL && sR) {
            trimPwmL = constrain(atoi(sL), -100, 100);
            trimPwmR = constrain(atoi(sR), -100, 100);
            // Đặt mốc lệch quãng đường hiện tại làm offset để PID encoder không chống lại trim
            noInterrupts();
            long cL = encLeft;
            long cR = encRight;
            interrupts();
            float dL = ((cL - startEncL) / leftPPR) * wheelCirc;
            float dR = ((cR - startEncR) / rightPPR) * wheelCirc;
            encDiffOffset = dL - dR;
            // Giữ nguyên targetHeading chuẩn của cạnh hình chữ nhật (0, -90, -180, 90) để không làm méo quỹ đạo và phản hồi lái tức thì
            Serial.print(">>> TRIM cap nhat: L=");
            Serial.print(trimPwmL);
            Serial.print(", R=");
            Serial.print(trimPwmR);
            Serial.print(" | targetHeading=");
            Serial.println(targetHeading, 1);
        }
        return;
    }

    // CMD,DIST,<dist_straight>,<dist_after_turn> -> đổi quãng đi thẳng và quãng sau khi quay
    if (strcmp(name, "DIST") == 0) {
        char* sDist1 = strtok(NULL, ",");
        char* sDist2 = strtok(NULL, ",");
        if (sDist1) {
            TARGET_DIST_STRAIGHT_MM = atof(sDist1);
            if (sDist2) {
                TARGET_DIST_AFTER_TURN_MM = atof(sDist2);
            }
            Serial.print(">>> Cap nhat: Thang=");
            Serial.print(TARGET_DIST_STRAIGHT_MM, 0);
            Serial.print(" mm | Sau quay=");
            Serial.print(TARGET_DIST_AFTER_TURN_MM, 0);
            Serial.println(" mm");
        }
        return;
    }

    // CMD,KP,<val> -> đổi hệ số KP_HEADING
    if (strcmp(name, "KP") == 0) {
        char* sKp = strtok(NULL, ",");
        if (sKp) {
            KP_HEADING = atof(sKp);
            Serial.print(">>> Cap nhat KP_HEADING = ");
            Serial.println(KP_HEADING, 2);
        }
        return;
    }

    if (strcmp(name, "CLEAR") == 0) {
        overridePwmL = -999;
        overridePwmR = -999;
        noInterrupts();
        startEncL = encLeft;
        startEncR = encRight;
        interrupts();
        return;
    }

    // CMD,DRIVE,<pwmL>,<pwmR>
    if (strcmp(name, "DRIVE") == 0) {
        char* sL = strtok(NULL, ",");
        char* sR = strtok(NULL, ",");
        if (!sL || !sR) return;
        overridePwmL = constrain(atoi(sL), -255, 255);
        overridePwmR = constrain(atoi(sR), -255, 255);
        return;
    }

    // CMD,IR,LEFT / RIGHT / CLEAR
    if (strcmp(name, "IR") == 0) {
        char* val_str = strtok(NULL, ",");
        if (!val_str) return;
        const int IR_BOOST_PWM = 165;
        const int IR_WEAK_PWM  = 10;
        if (strcmp(val_str, "LEFT") == 0) {
            overridePwmL = IR_WEAK_PWM;
            overridePwmR = IR_BOOST_PWM;
        } else if (strcmp(val_str, "RIGHT") == 0) {
            overridePwmL = IR_BOOST_PWM;
            overridePwmR = IR_WEAK_PWM;
        } else if (strcmp(val_str, "CLEAR") == 0) {
            overridePwmL = -999;
            overridePwmR = -999;
        }
        return;
    }
}

void checkPiCommand() {
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            if (cmdBufIdx > 0) {
                cmdBuf[cmdBufIdx] = '\0';
                processPiCommand(cmdBuf);
                cmdBufIdx = 0;
            }
        } else if (cmdBufIdx < CMD_BUF_SIZE - 1) {
            cmdBuf[cmdBufIdx++] = c;
        }
    }
}

// ============================================================
//  Setup
// ============================================================
void setup() {
    Serial.begin(115200);    
    // Chờ mở Serial
    while (!Serial) {
        delay(10);
    }
    delay(500);
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.println("\n=== STM32 Robot – Lo trinh Hinh Chu Nhat (Quay trai 90 do) ===");

    pinMode(ENC_L_A, INPUT_PULLUP); pinMode(ENC_L_B, INPUT_PULLUP);
    pinMode(ENC_R_A, INPUT_PULLUP); pinMode(ENC_R_B, INPUT_PULLUP);
    lastLeftA  = digitalRead(ENC_L_A);
    lastRightA = digitalRead(ENC_R_A);
    attachInterrupt(digitalPinToInterrupt(ENC_L_A), isr_leftA,  CHANGE);
    attachInterrupt(digitalPinToInterrupt(ENC_R_A), isr_rightA, CHANGE);

    setupPWM();
    Wire.begin();
    delay(300);

    if (!bnoInit()) {
        Serial.println("!!! BNO055 FAILED!");
        while (true) { digitalWrite(LED_PIN, !digitalRead(LED_PIN)); delay(200); }
    }

    delay(5000);
    headingZeroRaw = readHeadingRaw();
    Serial.print(">>> Zero raw = "); Serial.print(headingZeroRaw, 1); Serial.println(" deg");

    digitalWrite(LED_PIN, HIGH); delay(300); digitalWrite(LED_PIN, LOW);
    noInterrupts();
    startEncL = encLeft;
    startEncR = encRight;
    interrupts();
    kfHeading.init(0.0f);
    targetHeading = 0.0f;
    rectSide = 0;
    navState = NAV_DRIVE_STRAIGHT;
    robotMode = MODE_STOP; // Chờ lệnh CMD,START từ Python
    Serial.print(">>> STM32 san sang! Hinh chu nhat: Thang=");
    Serial.print(TARGET_DIST_STRAIGHT_MM, 0);
    Serial.print("mm, Sau quay=");
    Serial.print(TARGET_DIST_AFTER_TURN_MM, 0);
    Serial.println("mm, re trai 90 do.");
}

// ============================================================
//  Loop
// ============================================================
void loop() {
    checkPiCommand();

    static unsigned long lastIMU = 0;
    unsigned long now = millis();

    // Gửi $IMU định kỳ (heading chỉ để Pi đọc/log)
    if (now - lastIMU >= IMU_INTERVAL_MS) {
        lastIMU = now;
        sendIMUPacket();
    }

    if (robotMode == MODE_STOP) {
        setWheelPWM(0, 0);
        noInterrupts();
        prevEncL = encLeft;
        prevEncR = encRight;
        interrupts();
        lastControlMs = millis();
        return;
    }

    // Nếu Pi đã gửi CMD,DRIVE hoặc CMD,IR → dùng override đó
    if (overridePwmL != -999) {
        setWheelPWM(overridePwmL, overridePwmR);
        noInterrupts();
        startEncL = encLeft;
        startEncR = encRight;
        prevEncL  = encLeft;
        prevEncR  = encRight;
        interrupts();
        lastControlMs = millis();
        return;
    }

    // Chu kỳ điều khiển 20ms
    unsigned long nowMs = millis();
    float dt = (nowMs - lastControlMs) / 1000.0f;
    if (dt > 0.1f) dt = STRAIGHT_INTERVAL_MS / 1000.0f;

    if (dt >= (STRAIGHT_INTERVAL_MS / 1000.0f)) {
        lastControlMs = nowMs;

        long cL, cR;
        noInterrupts();
        cL = encLeft;
        cR = encRight;
        interrupts();

        // Quãng đường di chuyển trong chu kỳ dt của 2 bánh (mm)
        float dL = ((cL - prevEncL) / leftPPR) * wheelCirc;
        float dR = ((cR - prevEncR) / rightPPR) * wheelCirc;
        prevEncL = cL;
        prevEncR = cR;

        // Vận tốc góc tính từ encoder (deg/s)
        float rateEnc = ((dL - dR) / WHEEL_BASE_MM) * (180.0f / 3.14159265f) / dt;

        // Góc hướng đo từ BNO055 (deg)
        float bnoAngle = readHeadingMap();

        // Hợp nhất dữ liệu cảm biến bằng bộ lọc Kalman (luôn cập nhật liên tục mọi trạng thái)
        float filteredHeading = kfHeading.update(bnoAngle, rateEnc, dt);

        // State machine điều khiển trong loop
        switch (navState) {
            case NAV_DRIVE_STRAIGHT: {
                // Quãng đường tích luỹ của từng bánh từ lúc bắt đầu đoạn thẳng (mm)
                float totalDistL = ((cL - startEncL) / leftPPR) * wheelCirc;
                float totalDistR = ((cR - startEncR) / rightPPR) * wheelCirc;
                float currentDist = (totalDistL + totalDistR) / 2.0f;
                float distDiff   = (totalDistL - totalDistR) - encDiffOffset;

                // Xác định quãng đường mục tiêu cho cạnh hiện tại:
                // rectSide = 0, 2 (cạnh 1 & 3): TARGET_DIST_STRAIGHT_MM
                // rectSide = 1, 3 (cạnh 2 & 4): TARGET_DIST_AFTER_TURN_MM
                float currentTargetDist = (rectSide % 2 == 0) ? TARGET_DIST_STRAIGHT_MM : TARGET_DIST_AFTER_TURN_MM;

                // Tính toán PWM tăng tốc từ từ (Soft-Start tránh giật và trượt bánh)
                unsigned long driveElapsedMs = nowMs - straightStartMs;
                float currentBasePwm = (float)BASE_PWM;
                if (driveElapsedMs < (unsigned long)ACCEL_RAMP_MS) {
                    float progress = (float)driveElapsedMs / ACCEL_RAMP_MS;
                    currentBasePwm = START_PWM_MIN + progress * ((float)BASE_PWM - START_PWM_MIN);
                }

                // Kiểm tra xem đã đi đủ quãng đường cạnh hiện tại chưa
                if (currentDist >= currentTargetDist) {
                    setWheelPWM(0, 0);
                    trimPwmL = 0;
                    trimPwmR = 0;
                    encDiffOffset = 0.0f;
                    navState = NAV_PAUSE_AFTER_STRAIGHT;
                    pauseStartMs = nowMs;
                    Serial.print(">>> [NAV] Canh ");
                    Serial.print(rectSide + 1);
                    Serial.print("/4: Da di du ");
                    Serial.print(currentDist, 1);
                    Serial.println(" mm. Dung on dinh...");
                } else {
                    // 1. Sai số góc hướng so với targetHeading hiện tại
                    float headingErr = wrap180(targetHeading - filteredHeading);

                    // 2. Bù lái kết hợp góc (Kalman) + lệch quãng đường 2 bánh (Encoder)
                    float steering = (KP_HEADING * headingErr * GYRO_Z_SIGN) - (K_ENC_DIFF * distDiff);

                    // Giới hạn steering theo PWM hiện tại để tránh 1 bánh bị hãm quá mức lúc khởi động mềm
                    float maxSteer = currentBasePwm * 0.45f;
                    if (maxSteer < 6.0f) maxSteer = 6.0f;
                    steering = constrain(steering, -maxSteer, maxSteer);

                    int pwmL = constrain((int)(currentBasePwm + steering + trimPwmL), 0, 255);
                    int pwmR = constrain((int)(currentBasePwm - steering + trimPwmR), 0, 255);
                    setWheelPWM(pwmL, pwmR);
                }
                break;
            }

            case NAV_PAUSE_AFTER_STRAIGHT: {
                setWheelPWM(0, 0);
                if (nowMs - pauseStartMs >= PAUSE_BETWEEN_STATES_MS) {
                    // Cập nhật target heading: quay trái 90 độ (trừ đi TARGET_TURN_DEG)
                    targetHeading = wrap180(targetHeading - TARGET_TURN_DEG);
                    navState = NAV_TURN_LEFT;
                    Serial.print(">>> [NAV] Quay trai goc ");
                    Serial.print(rectSide + 1);
                    Serial.print("/4 (90 deg). Huong muc tieu: ");
                    Serial.print(targetHeading, 1);
                    Serial.println(" deg");
                }
                break;
            }

            case NAV_TURN_LEFT: {
                float turnErr = wrap180(targetHeading - filteredHeading);

                if (abs(turnErr) <= TURN_TOLERANCE_DEG) {
                    setWheelPWM(0, 0);
                    navState = NAV_PAUSE_AFTER_TURN;
                    pauseStartMs = nowMs;
                    Serial.print(">>> [NAV] Quay xong goc ");
                    Serial.print(rectSide + 1);
                    Serial.print("/4! Goc: ");
                    Serial.print(filteredHeading, 1);
                    Serial.println(" deg");
                } else {
                    // P controller quay góc tại chỗ
                    float pTerm = abs(turnErr) * KP_TURN;
                    int turnPwm = constrain((int)pTerm, TURN_PWM_MIN, TURN_PWM_MAX);

                    if (turnErr < 0) {
                        // Cần quay trái: bánh trái lùi, bánh phải tiến
                        setWheelPWM(-turnPwm, turnPwm);
                    } else {
                        // Lỡ lố sang trái -> quay phải bù lại: bánh trái tiến, bánh phải lùi
                        setWheelPWM(turnPwm, -turnPwm);
                    }
                }
                break;
            }

            case NAV_PAUSE_AFTER_TURN: {
                setWheelPWM(0, 0);
                if (nowMs - pauseStartMs >= PAUSE_BETWEEN_STATES_MS) {
                    rectSide++;
                    if (rectSide < 4) {
                        // Reset mốc encoder cho cạnh tiếp theo trong hình chữ nhật
                        noInterrupts();
                        startEncL = encLeft;
                        startEncR = encRight;
                        interrupts();
                        encDiffOffset = 0.0f;
                        trimPwmL = 0;
                        trimPwmR = 0;
                        straightStartMs = millis();
                        navState = NAV_DRIVE_STRAIGHT;
                        float nextDist = (rectSide % 2 == 0) ? TARGET_DIST_STRAIGHT_MM : TARGET_DIST_AFTER_TURN_MM;
                        Serial.print(">>> [NAV] Canh ");
                        Serial.print(rectSide + 1);
                        Serial.print("/4: Di tiep ");
                        Serial.print(nextDist, 0);
                        Serial.print(" mm, huong ");
                        Serial.print(targetHeading, 1);
                        Serial.println(" deg");
                    } else {
                        // Đã đi trọn vẹn 4 cạnh và 4 góc quay của hình chữ nhật
                        if (ENABLE_CONTINUOUS_LOOP) {
                            rectSide = 0;
                            noInterrupts();
                            startEncL = encLeft;
                            startEncR = encRight;
                            interrupts();
                            encDiffOffset = 0.0f;
                            trimPwmL = 0;
                            trimPwmR = 0;
                            straightStartMs = millis();
                            navState = NAV_DRIVE_STRAIGHT;
                            Serial.println(">>> [NAV] Hoan thanh 1 hinh chu nhat! Lap lai vong tiep theo...");
                        } else {
                            navState = NAV_DONE;
                            robotMode = MODE_STOP;
                            Serial.println(">>> [NAV] Hoan thanh tron ven hinh chu nhat (4 canh). Dung xe!");
                            for (int i = 0; i < 3; i++) {
                                Serial.println("$ROBOT,DONE");
                                delay(10);
                            }
                        }
                    }
                }
                break;
            }

            case NAV_DONE: {
                setWheelPWM(0, 0);
                static unsigned long lastDoneMs = 0;
                if (nowMs - lastDoneMs >= 500) {
                    lastDoneMs = nowMs;
                    Serial.println("$ROBOT,DONE");
                }
                break;
            }
        }
    }
}
