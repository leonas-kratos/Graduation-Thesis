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
//  Robot nose = -X axis of the BNO055 board.
//  No magnetometer: heading is relative to the startup direction.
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
#define BNO_GYR_Z_LSB     0x14

uint8_t BNO_ADDR = 0x28;
float headingZeroRaw = 0.0f;

enum RobotMode { MODE_NORMAL, MODE_RECOVERY, MODE_STOP };
volatile RobotMode robotMode = MODE_NORMAL;

volatile long    encLeft    = 0;
volatile long    encRight   = 0;
volatile uint8_t lastLeftA  = 0;
volatile uint8_t lastRightA = 0;

const float leftPPR   = 755.0f;
const float rightPPR  = 755.0f;
const float wheelCirc = 2.0f * 3.1416f * 32.5f;
const float WHEELBASE = 130.0f;
const float INTEGRAL_MAX        = 1000.0f;
const unsigned long DISPLAY_INTERVAL_MS = 50;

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

// BNO Euler yaw remapped so the robot nose (-X chip axis) is the reference.
// In IMUPLUS mode this yaw is relative; it is not magnetic north.
float readHeadingRaw() {
    uint8_t e[2];
    if (!bnoRead(0x1A, 2, e)) return 0.0f;
    float d = to16(e[0], e[1]) / 16.0f + 180.0f;   // -X chip
    while (d <    0.0f) d += 360.0f;
    while (d >= 360.0f) d -= 360.0f;
    return d;
}

// Wrap to [-180, +180).
static inline float wrap180(float d) {
    while (d >= 180.0f)  d -= 360.0f;
    while (d < -180.0f) d += 360.0f;
    return d;
}

// Robot heading in map frame [-180, +180).
//  0 deg   = robot nose points to +X map
// +90 deg  = robot nose points to +Y map (CW)
// -90 deg  = robot nose points to -Y map (CCW)
// +/-180   = robot nose points to -X map
float readHeadingMap() {
    return wrap180(readHeadingRaw() - headingZeroRaw + STARTUP_MAP_HEADING_DEG);
}

float readGyroDps() {
    uint8_t buf[2];
    if (!bnoRead(BNO_GYR_Z_LSB, 2, buf)) return 0.0f;
    return GYRO_Z_SIGN * to16(buf[0], buf[1]) / 16.0f;
}

// ============================================================
//  IMU packet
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

    // Fusion packet expected by Pi: $IMU,<v_mm_s>,<gyro_z_dps>
    Serial.print("$IMU,");
    Serial.print(v_mm_s, 2);
    Serial.print(",");
    Serial.println(readGyroDps(), 2);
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
    Serial.println(">>> BNO055 mode = IMUPLUS (no EEPROM calibration)");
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
//  PWM / Motor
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

float computePID(float setpoint, float measured,
                 float &prevError, float &integral, float dt,
                 float Kp, float Ki, float Kd, float integralMax) {
    float error = setpoint - measured;
    integral    = constrain(integral + error * dt, -integralMax, integralMax);
    float deriv = (dt > 1e-6f) ? (error - prevError) / dt : 0.0f;
    prevError   = error;
    return Kp * error + Ki * integral + Kd * deriv;
}

// ============================================================
//  Quay đến góc map frame [-180, +180)
//  targetMapDeg:
//    0°   = đầu xe nhìn +X map
//   +90°  = đầu xe nhìn +Y map  (CW)
//   -90°  = đầu xe nhìn -Y map  (CCW)
//  ±180°  = đầu xe nhìn -X map
// ============================================================
void turnToMapAngle(float targetMapDeg) {
    const float TOLERANCE    = 1.5f;
    const int   TURN_BASE    = 25;
    const int   TURN_MIN_PWM = 30;
    const int   TURN_MAX_PWM = 100;
    const unsigned long TIMEOUT_MS = 12000;

    Serial.print("[TURN] target = ");
    Serial.print(targetMapDeg, 1); Serial.println(" deg (map frame)");

    unsigned long startMs    = millis();
    unsigned long lastUpdate = millis();
    unsigned long lastIMU    = millis();

    while (true) {
        if (millis() - startMs > TIMEOUT_MS) {
            Serial.println("[TURN] TIMEOUT"); break;
        }
        if (millis() - lastUpdate >= 10) {
            lastUpdate = millis();
            float current = readHeadingMap();
            float error   = wrap180(targetMapDeg - current);

            if (fabs(error) <= TOLERANCE) {
                Serial.print("[TURN] Done. MapAngle = ");
                Serial.println(current, 1);
                break;
            }
            int pwm = constrain(TURN_BASE + (int)(fabs(error) * 0.4f),
                                TURN_MIN_PWM, TURN_MAX_PWM);
            if (error > 0) setWheelPWM( pwm, -pwm);
            else           setWheelPWM(-pwm,  pwm);
        }
        if (millis() - lastIMU >= DISPLAY_INTERVAL_MS) {
            lastIMU = millis();
            sendIMUPacket();
        }
    }
    setWheelPWM(0, 0);
    Serial.println("ACK,TURN,DONE");
    delay(300);
}

// ============================================================
//  Di thẳng, giữ hướng bằng map frame
// ============================================================
void runForwardDistanceMm(float distance_mm) {
    Serial.print("[FWD] "); Serial.print(distance_mm, 1); Serial.println(" mm");
    distance_mm += 100;

    long startL, startR;
    noInterrupts(); startL = encLeft; startR = encRight; interrupts();

    float targetMapDeg = readHeadingMap();   // giữ hướng hiện tại trong map frame

    long targetL = (long)(distance_mm / wheelCirc * leftPPR);
    long targetR = (long)(distance_mm / wheelCirc * rightPPR);

    const int   BASE_PWM    = 55, MAX_PWM = 70;
    const float Kp_yaw      = 8.0f;
    const float Kp_rpm      = 3.0f, Ki_rpm = 0.02f, Kd_rpm = 0.1f;
    const float RPM_PID_MAX = 20.0f;

    float prevError_L=0, prevError_R=0, integral_L=0, integral_R=0;
    unsigned long lastTime = millis();
    unsigned long lastIMU  = millis();
    long lastEncL = startL, lastEncR = startR;

    while (true) {
        unsigned long now = millis();
        long cL, cR;
        noInterrupts(); cL = encLeft; cR = encRight; interrupts();

        if ((cL - startL) >= targetL && (cR - startR) >= targetR) break;

        float yawError      = wrap180(targetMapDeg - readHeadingMap());
        float yawCorrection = Kp_yaw * yawError;

        float dt = (now - lastTime) / 1000.0f;
        if (dt >= 0.02f) {
            lastTime = now;
            long dL = cL - lastEncL, dR = cR - lastEncR;
            lastEncL = cL; lastEncR = cR;

            float rpmL = (dL / leftPPR)  / dt * 60.0f;
            float rpmR = (dR / rightPPR) / dt * 60.0f;
            float outL = constrain(computePID(100.f, rpmL, prevError_L, integral_L, dt,
                                              Kp_rpm, Ki_rpm, Kd_rpm, INTEGRAL_MAX),
                                   -RPM_PID_MAX, RPM_PID_MAX);
            float outR = constrain(computePID(100.f, rpmR, prevError_R, integral_R, dt,
                                              Kp_rpm, Ki_rpm, Kd_rpm, INTEGRAL_MAX),
                                   -RPM_PID_MAX, RPM_PID_MAX);
            int pwmL = constrain(BASE_PWM + (int)outL + (int)yawCorrection, 0, MAX_PWM);
            int pwmR = constrain(BASE_PWM + (int)outR - (int)yawCorrection, 0, MAX_PWM);
            setWheelPWM(pwmL, pwmR);
        }

        if (now - lastIMU >= DISPLAY_INTERVAL_MS) {
            lastIMU = now;
            sendIMUPacket();
        }
    }
    analogWrite(PWMA, 0); analogWrite(PWMB, 0);
    Serial.println("ACK,FORWARD,DONE");
    delay(300);
}

// ============================================================
//  Nhận lệnh từ Pi 4
//  CMD,TURN,<deg>    → deg là góc map frame [-180, +180)
//  CMD,FORWARD,<mm>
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
    char* val_str = strtok(NULL, ",");

    if (strcmp(name, "STOP") == 0) {
        analogWrite(PWMA, 0); analogWrite(PWMB, 0);
        robotMode = MODE_STOP;
        Serial.println("[CMD] STOP");
        return;
    }
    if (strcmp(name, "RESUME") == 0) {
        robotMode = MODE_NORMAL;
        Serial.println("[CMD] RESUME");
        return;
    }
    if (strcmp(name, "TURN") == 0 && val_str) {
        robotMode = MODE_RECOVERY;
        turnToMapAngle(atof(val_str));
        return;
    }
    if (strcmp(name, "FORWARD") == 0 && val_str) {
        float dist_mm = atof(val_str);
        if (dist_mm < 10.0f || dist_mm > 30000.0f) return;
        robotMode = MODE_RECOVERY;
        runForwardDistanceMm(dist_mm);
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
    delay(1000);
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.println("\n=== STM32 Robot (BNO055 IMUPLUS, no magnetometer) ===");
    Serial.print(">>> STARTUP_MAP_HEADING_DEG = ");
    Serial.print(STARTUP_MAP_HEADING_DEG, 2);
    Serial.println(" deg");
    Serial.println(">>> Dat dau xe theo goc map nay khi reset de lay moc yaw.");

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

    delay(1000);
    headingZeroRaw = readHeadingRaw();
    Serial.print(">>> Zero raw heading = ");
    Serial.print(headingZeroRaw, 1);
    Serial.println(" deg");

    digitalWrite(LED_PIN, HIGH); delay(300); digitalWrite(LED_PIN, LOW);

    Serial.print(">>> San sang! Heading hien tai = ");
    Serial.print(readHeadingMap(), 1);
    Serial.println(" deg (so voi +X map)");
}

// ============================================================
//  Loop
// ============================================================
void loop() {
    turnToMapAngle(90);
    runForwardDistanceMm(500);
    turnToMapAngle(180);
    runForwardDistanceMm(500);
    turnToMapAngle(270);
    runForwardDistanceMm(500);
    turnToMapAngle(0);
    runForwardDistanceMm(500);
    turnToMapAngle(-90);
    runForwardDistanceMm(500);
    turnToMapAngle(-180);
    runForwardDistanceMm(500);
}
