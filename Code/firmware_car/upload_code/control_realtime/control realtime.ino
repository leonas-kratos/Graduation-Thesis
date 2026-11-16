#include <Arduino.h>
#include <Wire.h>

// ==== Pin mapping ====
#define ENC_L_A PA7
#define ENC_L_B PA6
#define ENC_R_A PA0
#define ENC_R_B PA1

#define PWMA PA8
#define AIN1 PB11
#define AIN2 PB10

#define PWMB PA9
#define BIN1 PB12
#define BIN2 PB13

#define MPU6050_ADDR 0x68

// ====== CONFIGURATION ======
#define INITIAL_DIRECTION 0
#define CELL_DISTANCE_CM 60

// Ma trận 3x3
int grid[3][3] = {
    {0, 0, 0},
    {0, 0, 0},
    {0, 0, 0}
};

// ====== MPU6050 =============
float gzOffset = 0;
float angleYaw = 0;
unsigned long lastIMUTime = 0;
static unsigned long lastIMUTimeMicros = 0;

// ====== A* Navigation =============
#define GRID_SIZE 3
#define MAX_PATH 20

struct Point {
    int x, y;
};

struct Node {
    Point pos;
    int g, h, f;
    Point parent;
};

Point path[MAX_PATH];
int pathLength = 0;
int currentDirection = INITIAL_DIRECTION;
Point currentPosition = {0, 0};
Point startPosition = {0, 0};
Point goalPosition = {0, 0};

// ====== Motor & Encoder ======
volatile long encLeft = 0;
volatile long encRight = 0;
volatile uint8_t lastLeftA  = 0;
volatile uint8_t lastRightA = 0;

const int PWM_ABS_MAX = 100;
float leftPPR = 755.00, rightPPR = 755.00;
float leftMotorGain = 1.0, rightMotorGain = 1.0;

const float INTEGRAL_MAX = 1000.0;
const unsigned long SOFT_START_DURATION = 3000;

// ====== LIVE CONTROL TYPES ======
enum LiveMotion {
    LIVE_STOP = 0,
    LIVE_FORWARD,
    LIVE_BACKWARD,
    LIVE_TURN_LEFT,
    LIVE_TURN_RIGHT
};

enum LiveCommand {
    CMD_NONE = 0,
    CMD_FORWARD,
    CMD_BACKWARD,
    CMD_LEFT,
    CMD_RIGHT,
    CMD_STOP
};

LiveMotion liveMotion = LIVE_STOP;
unsigned long lastLiveCommandMs = 0;
int telemetryPwmLeft = 0;
int telemetryPwmRight = 0;
float telemetryYawRateDps = 0.0f;

// ====== MPU6050 Functions ======
void writeRegister(uint8_t reg, uint8_t data) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(reg);
    Wire.write(data);
    Wire.endTransmission();
}

void readBytes(uint8_t reg, uint8_t count, uint8_t *dest) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(reg);
    Wire.endTransmission(false);
    Wire.requestFrom(MPU6050_ADDR, count);
    for (int i = 0; i < count; i++) dest[i] = Wire.read();
}

void calibrateMPU6050() {
    Serial.println(">>> Calibrating MPU6050 (keep still)...");
    delay(1000);

    digitalWrite(PC13, HIGH);
    delay(500);

    uint8_t dummy[14];
    for (int k = 0; k < 10; k++) {
        readBytes(0x3B, 14, dummy);
        delay(2);
    }

    const int samples = 500;
    long gzSum = 0;

    for (int i = 0; i < samples; i++) {
        uint8_t data[14];
        readBytes(0x3B, 14, data);

        int16_t gzRaw = (int16_t)((data[12] << 8) | data[13]);
        gzSum += gzRaw;

        if (i % 50 == 0) Serial.print(".");
        delay(2);
    }

    gzOffset = gzSum / (float)samples;

    Serial.println("\n>>> MPU6050 calibrated!");
    Serial.print("    Gyro Z offset (raw): ");
    Serial.println(gzOffset, 2);

    digitalWrite(PC13, LOW);
    delay(500);
}

// Trả về cả gz (°/s) qua con trỏ, để tránh đọc I2C 2 lần trong 1 chu kỳ
float getYawRate() {
    uint8_t data[14];
    readBytes(0x3B, 14, data);

    int16_t gzRaw = (int16_t)((data[12] << 8) | data[13]);
    float gz = -((gzRaw - gzOffset) / 131.0f);

    return gz;
}

void resetYawIntegrationTimestamp() {
    lastIMUTimeMicros = micros();
}

// Phiên bản mới: trả về yaw rate (°/s) vừa đọc để tái sử dụng, không đọc I2C lần 2
float updateYawAngleAndGetRate() {
    unsigned long nowMicros = micros();
    if (lastIMUTimeMicros == 0) {
        lastIMUTimeMicros = nowMicros;
        return 0.0f;
    }
    float dt = (nowMicros - lastIMUTimeMicros) / 1000000.0f;
    lastIMUTimeMicros = nowMicros;
    if (dt <= 0.0f || dt > 1.0f) return 0.0f;

    float gz = getYawRate();   // chỉ đọc I2C 1 lần duy nhất
    angleYaw += gz * dt;

    return gz;  // trả về để hiển thị
}

// Giữ lại hàm cũ để tương thích với turnLeft90 / turnRight90
void updateYawAngle() {
    updateYawAngleAndGetRate();
}

// ====== A* Algorithm ======
int heuristic(Point a, Point b) {
    return abs(a.x - b.x) + abs(a.y - b.y);
}

bool isValid(int x, int y) {
    return x >= 0 && x < GRID_SIZE && y >= 0 && y < GRID_SIZE && grid[y][x] == 0;
}

bool findPath(Point start, Point goal) {
    if(!isValid(start.x, start.y) || !isValid(goal.x, goal.y)) return false;
    
    Node openList[GRID_SIZE * GRID_SIZE];
    int openCount = 0;
    
    bool closedList[GRID_SIZE][GRID_SIZE] = {false};
    Node nodeDetails[GRID_SIZE][GRID_SIZE];
    
    for(int i = 0; i < GRID_SIZE; i++) {
        for(int j = 0; j < GRID_SIZE; j++) {
            nodeDetails[i][j].f = nodeDetails[i][j].g = nodeDetails[i][j].h = 10000;
            nodeDetails[i][j].parent = {-1, -1};
        }
    }
    
    nodeDetails[start.y][start.x].g = 0;
    nodeDetails[start.y][start.x].h = heuristic(start, goal);
    nodeDetails[start.y][start.x].f = nodeDetails[start.y][start.x].h;
    nodeDetails[start.y][start.x].pos = start;
    nodeDetails[start.y][start.x].parent = start;
    
    openList[openCount++] = nodeDetails[start.y][start.x];
    
    int dx[] = {0, 1, 0, -1};
    int dy[] = {-1, 0, 1, 0};
    
    while(openCount > 0) {
        int minIdx = 0;
        for(int i = 1; i < openCount; i++) {
            if(openList[i].f < openList[minIdx].f) {
                minIdx = i;
            }
        }
        
        Node current = openList[minIdx];
        
        for(int i = minIdx; i < openCount - 1; i++) {
            openList[i] = openList[i + 1];
        }
        openCount--;
        
        if(closedList[current.pos.y][current.pos.x]) continue;
        closedList[current.pos.y][current.pos.x] = true;
        
        if(current.pos.x == goal.x && current.pos.y == goal.y) {
            pathLength = 0;
            Point temp = goal;
            while(!(temp.x == start.x && temp.y == start.y)) {
                path[pathLength++] = temp;
                temp = nodeDetails[temp.y][temp.x].parent;
            }
            path[pathLength++] = start;
            
            for(int i = 0; i < pathLength / 2; i++) {
                Point t = path[i];
                path[i] = path[pathLength - 1 - i];
                path[pathLength - 1 - i] = t;
            }
            
            return true;
        }
        
        for(int i = 0; i < 4; i++) {
            int newX = current.pos.x + dx[i];
            int newY = current.pos.y + dy[i];
            
            if(isValid(newX, newY) && !closedList[newY][newX]) {
                int newG = nodeDetails[current.pos.y][current.pos.x].g + 1;
                int newH = heuristic({newX, newY}, goal);
                int newF = newG + newH;
                
                if(nodeDetails[newY][newX].f > newF) {
                    nodeDetails[newY][newX].g = newG;
                    nodeDetails[newY][newX].h = newH;
                    nodeDetails[newY][newX].f = newF;
                    nodeDetails[newY][newX].parent = current.pos;
                    nodeDetails[newY][newX].pos = {newX, newY};
                    
                    openList[openCount++] = nodeDetails[newY][newX];
                }
            }
        }
    }
    
    return false;
}

// ====== Encoder ISR ======
void isr_leftA() {
    uint8_t a = digitalRead(ENC_L_A);
    uint8_t b = digitalRead(ENC_L_B);
    if (a != lastLeftA) {
        if (a == b) encLeft--;
        else        encLeft++;
        lastLeftA = a;
    }
}

void isr_rightA() {
    uint8_t a = digitalRead(ENC_R_A);
    uint8_t b = digitalRead(ENC_R_B);
    if (a != lastRightA) {
        if (a == b) encRight--;
        else        encRight++;
        lastRightA = a;
    }
}

// ====== PWM Setup ======
void setupPWM() {
    pinMode(AIN1, OUTPUT); pinMode(AIN2, OUTPUT); pinMode(PWMA, OUTPUT);
    pinMode(BIN1, OUTPUT); pinMode(BIN2, OUTPUT); pinMode(PWMB, OUTPUT);
    analogWrite(PWMA, 0); analogWrite(PWMB, 0);
}

void setWheelPWM(int pwmLeft, int pwmRight) {
    telemetryPwmLeft = pwmLeft;
    telemetryPwmRight = pwmRight;
    if (pwmLeft >= 0) {
        digitalWrite(AIN1, HIGH); digitalWrite(AIN2, LOW);
        analogWrite(PWMA, pwmLeft);
    } else {
        digitalWrite(AIN1, LOW); digitalWrite(AIN2, HIGH);
        analogWrite(PWMA, -pwmLeft);
    }
    if (pwmRight >= 0) {
        digitalWrite(BIN1, HIGH); digitalWrite(BIN2, LOW);
        analogWrite(PWMB, pwmRight);
    } else {
        digitalWrite(BIN1, LOW); digitalWrite(BIN2, HIGH);
        analogWrite(PWMB, -pwmRight);
    }
}

// ====== PID Control ======
float computePID(float setpoint, float measured, float &prevError, float &integral, float dt,
                 float Kp, float Ki, float Kd, float integralMax) {
    float error = setpoint - measured;
    integral += error * dt;
    integral = constrain(integral, -integralMax, integralMax);
    float derivative = (dt > 1e-6f) ? (error - prevError) / dt : 0.0f;
    prevError = error;
    return Kp * error + Ki * integral + Kd * derivative;
}

// ====== Turn Control ======
#define TURN_ANGLE_TOLERANCE  0.75f
#define TURN_IMU_UPDATE_MS    10
#define TURN_TIMEOUT_MS       10000
#define TURN_BASE_PWM         25
#define TURN_PWM_MIN          30
#define TURN_PWM_MAX          100

void turnLeft90() {
    Serial.println(">>> Turning LEFT 90° (banh trai PWM am)");
    angleYaw = 0;
    resetYawIntegrationTimestamp();
    delay(50);

    const float targetAngle = -90.0f;
    unsigned long lastUpdate = millis();
    unsigned long startTime = millis();
    int pwm = TURN_PWM_MIN;

    while (true) {
        if (millis() - startTime > TURN_TIMEOUT_MS) {
            Serial.println("    TIMEOUT! Stopping...");
            break;
        }
        if (millis() - lastUpdate >= TURN_IMU_UPDATE_MS) {
            updateYawAngle();
            lastUpdate = millis();
            float error = targetAngle - angleYaw;
            Serial.print("    Angle: "); Serial.print(angleYaw, 1);
            Serial.print("° | Target: "); Serial.print(targetAngle, 1);
            Serial.print("° | Error: "); Serial.println(error, 1);
            if (fabs(error) <= TURN_ANGLE_TOLERANCE) {
                Serial.print("    Reached! Final angle: "); Serial.println(angleYaw, 1);
                break;
            }
            pwm = TURN_BASE_PWM + (int)(fabs(error) * 0.3f);
            pwm = constrain(pwm, TURN_PWM_MIN, TURN_PWM_MAX);
        }
        setWheelPWM(-pwm, pwm);
    }
    setWheelPWM(0, 0);
    delay(500);
    currentDirection = (currentDirection + 3) % 4;
}

void turnRight90() {
    Serial.println(">>> Turning RIGHT 90° (banh phai PWM am)");
    angleYaw = 0;
    resetYawIntegrationTimestamp();
    delay(50);

    const float targetAngle = 90.0f;
    unsigned long lastUpdate = millis();
    unsigned long startTime = millis();
    int pwm = TURN_PWM_MIN;

    while (true) {
        if (millis() - startTime > TURN_TIMEOUT_MS) {
            Serial.println("    TIMEOUT! Stopping...");
            break;
        }
        if (millis() - lastUpdate >= TURN_IMU_UPDATE_MS) {
            updateYawAngle();
            lastUpdate = millis();
            float error = targetAngle - angleYaw;
            Serial.print("    Angle: "); Serial.print(angleYaw, 1);
            Serial.print("° | Target: "); Serial.print(targetAngle, 1);
            Serial.print("° | Error: "); Serial.println(error, 1);
            if (fabs(error) <= TURN_ANGLE_TOLERANCE) {
                Serial.print("    Reached! Final angle: "); Serial.println(angleYaw, 1);
                break;
            }
            pwm = TURN_BASE_PWM + (int)(fabs(error) * 0.3f);
            pwm = constrain(pwm, TURN_PWM_MIN, TURN_PWM_MAX);
        }
        setWheelPWM(pwm, -pwm);
    }
    setWheelPWM(0, 0);
    delay(500);
    currentDirection = (currentDirection + 1) % 4;
}

void runForwardDistanceCm(float distance_cm) {
    Serial.print(">>> Moving forward: "); Serial.print(distance_cm); Serial.println(" cm");

    calibrateMPU6050();
    
    float wheelCirc = 2 * 3.1416 * 3.25;
    long targetCounts_L = (long)(distance_cm / wheelCirc * leftPPR);
    long targetCounts_R = (long)(distance_cm / wheelCirc * rightPPR);
    
    long startLeft = encLeft, startRight = encRight;
    angleYaw = 0;
    lastIMUTime = millis();
    resetYawIntegrationTimestamp();
    delay(50);
    float targetYaw = 0.0f;

    const int BASE_PWM = 65;
    const int MAX_PWM = 80;

    const float Kp_yaw = 8.0f, Ki_yaw = 0.0f, Kd_yaw = 0.0f;
    const float YAW_INTEGRAL_MAX = 10.0f;
    float prevYawError = 0.0f, yawIntegral = 0.0f;
    float yawCorrection = 0.0f;
    const unsigned long IMU_UPDATE_MS = 10;

    const float setRPM_L = 100.0f, setRPM_R = 100.0f;
    const float Kp_rpm = 3.0f, Ki_rpm = 0.02f, Kd_rpm = 0.1f;
    const float RPM_PID_MAX = 20.0f;
    float prevError_L = 0, prevError_R = 0, integral_L = 0, integral_R = 0;
    float output_L = 0, output_R = 0;

    const int YAW_FILTER_SIZE = 5;
    float yawHistory[YAW_FILTER_SIZE] = {0};
    int yawHistoryIndex = 0;
    
    unsigned long lastTime = millis();
    unsigned long lastIMUUpdate = millis();
    
    long lastEncL = startLeft, lastEncR = startRight;

    // ====== THÊM: biến lưu yaw rate hiện tại ======
    float currentYawRate = 0.0f;

    while (true) {
        unsigned long now = millis();
        
        // ====== THAY ĐỔI: dùng updateYawAngleAndGetRate() để lấy yaw rate cùng lúc ======
        if (now - lastIMUUpdate >= IMU_UPDATE_MS) {
            currentYawRate = updateYawAngleAndGetRate();   // đọc I2C 1 lần, trả về °/s
            lastIMUUpdate = now;
            
            yawHistory[yawHistoryIndex] = angleYaw;
            yawHistoryIndex = (yawHistoryIndex + 1) % YAW_FILTER_SIZE;
            float filteredYaw = 0.0f;
            for (int i = 0; i < YAW_FILTER_SIZE; i++) filteredYaw += yawHistory[i];
            filteredYaw /= (float)YAW_FILTER_SIZE;

            const float dtYaw = (IMU_UPDATE_MS / 1000.0f);
            yawCorrection = computePID(targetYaw, filteredYaw, prevYawError, yawIntegral, dtYaw,
                                       Kp_yaw, Ki_yaw, Kd_yaw, YAW_INTEGRAL_MAX);
        }
        
        float dt = (now - lastTime)/1000.0;
        if(dt >= 0.02) {
            lastTime = now;
            
            long countL, countR;
            noInterrupts();
            countL = encLeft; countR = encRight;
            interrupts();
            
            long deltaL = countL - lastEncL, deltaR = countR - lastEncR;
            lastEncL = countL; lastEncR = countR;

            float rpmL = (deltaL/leftPPR)/dt*60.0f;
            float rpmR = (deltaR/rightPPR)/dt*60.0f;
            output_L = computePID(setRPM_L, rpmL, prevError_L, integral_L, dt, Kp_rpm, Ki_rpm, Kd_rpm, INTEGRAL_MAX);
            output_R = computePID(setRPM_R, rpmR, prevError_R, integral_R, dt, Kp_rpm, Ki_rpm, Kd_rpm, INTEGRAL_MAX);
            output_L = constrain(output_L, -RPM_PID_MAX, RPM_PID_MAX);
            output_R = constrain(output_R, -RPM_PID_MAX, RPM_PID_MAX);

            int pwmL = BASE_PWM + (int)output_L + (int)yawCorrection;
            int pwmR = BASE_PWM + (int)output_R - (int)yawCorrection;
            pwmL = constrain(pwmL, 0, MAX_PWM);
            pwmR = constrain(pwmR, 0, MAX_PWM);
            
            digitalWrite(AIN1, HIGH); digitalWrite(AIN2, LOW); analogWrite(PWMA, pwmL);
            digitalWrite(BIN1, HIGH); digitalWrite(BIN2, LOW); analogWrite(PWMB, pwmR);
            
            long moved_L = countL - startLeft;
            long moved_R = countR - startRight;
            float progress_L = (targetCounts_L > 0) ? (float)moved_L / targetCounts_L * 100.0f : 0.0f;
            float progress_R = (targetCounts_R > 0) ? (float)moved_R / targetCounts_R * 100.0f : 0.0f;
            float progress = (progress_L + progress_R) * 0.5f;

            static unsigned long lastPrint = 0;
            if(now - lastPrint > 200){
                lastPrint = now;
                Serial.println(currentYawRate, 2);
            }
            if(moved_L >= targetCounts_L && moved_R >= targetCounts_R) break;
        }
    }
    
    analogWrite(PWMA, 0); analogWrite(PWMB, 0);
    Serial.print("Final Yaw deviation: "); Serial.println(angleYaw,1);
    delay(500);
}

// ====== Navigation ======
void navigatePath() {
    Serial.println("\n========== NAVIGATION START ==========");
    
    for(int i = 0; i < pathLength - 1; i++) {
        Point current = path[i];
        Point next = path[i + 1];
        
        Serial.print(">>> Step "); Serial.print(i + 1); Serial.print("/"); Serial.print(pathLength - 1);
        Serial.print(": ("); Serial.print(current.x); Serial.print(","); Serial.print(current.y);
        Serial.print(") -> ("); Serial.print(next.x); Serial.print(","); Serial.print(next.y);
        Serial.println(")");
        
        int targetDir;
        if(next.y < current.y)      targetDir = 0;
        else if(next.x > current.x) targetDir = 1;
        else if(next.y > current.y) targetDir = 2;
        else if(next.x < current.x) targetDir = 3;
        
        int turnNeeded = (targetDir - currentDirection + 4) % 4;
        if(turnNeeded == 1) {
            turnRight90();
        } else if(turnNeeded == 2) {
            Serial.println(">>> Turning 180°");
            turnRight90();
            delay(500);
            turnRight90();
        } else if(turnNeeded == 3) {
            turnLeft90();
        }
        
        Serial.print(">>> Moving forward "); Serial.print(CELL_DISTANCE_CM); Serial.println(" cm");
        runForwardDistanceCm(CELL_DISTANCE_CM);
        
        currentPosition = next;
    }
    
    Serial.println("========== NAVIGATION END ==========\n");
}

void executeNavigation(Point start, Point goal) {
    startPosition = start;
    goalPosition = goal;
    
    currentPosition = start;
    currentDirection = INITIAL_DIRECTION;
    
    Serial.print("\n>>> Navigation TO GOAL: (");
    Serial.print(start.x); Serial.print(","); Serial.print(start.y);
    Serial.print(") -> (");
    Serial.print(goal.x); Serial.print(","); Serial.print(goal.y);
    Serial.println(")");
    
    if(findPath(start, goal)) {
        Serial.println(">>> Path found! Starting navigation...");
        navigatePath();
        Serial.println(">>> Reached goal!");
        Serial.println(">>> Returning to start...");
        delay(500);
        
        Serial.print("\n>>> Navigation TO START: (");
        Serial.print(goal.x); Serial.print(","); Serial.print(goal.y);
        Serial.print(") -> (");
        Serial.print(start.x); Serial.print(","); Serial.print(start.y);
        Serial.println(")");
        
        if(findPath(goal, start)) {
            Serial.println(">>> Path found! Returning...");
            navigatePath();
            Serial.println(">>> Successfully returned to start!");
            currentPosition = start;
        } else {
            Serial.println(">>> ERROR: Cannot find path back!");
        }
        
    } else {
        Serial.println(">>> ERROR: No path found!");
    }
}

// ====== LIVE CONTROL ======
const int LIVE_PWM_FORWARD = 60;
const int LIVE_PWM_BACKWARD = 55;
const int LIVE_PWM_TURN = 52;
const unsigned long LIVE_COMMAND_TIMEOUT_MS = 140;

LiveCommand readLiveCommand() {
    static uint8_t escState = 0;
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (escState == 0) {
            if (c == 0x1B) {
                escState = 1;
            } else if (c == 'w' || c == 'W' || c == 'f' || c == 'F') {
                return CMD_FORWARD;
            } else if (c == 's' || c == 'S' || c == 'b' || c == 'B') {
                return CMD_BACKWARD;
            } else if (c == 'a' || c == 'A' || c == 'l' || c == 'L') {
                return CMD_LEFT;
            } else if (c == 'd' || c == 'D' || c == 'r' || c == 'R') {
                return CMD_RIGHT;
            } else if (c == 'x' || c == 'X' || c == 'q' || c == 'Q' || c == ' ') {
                return CMD_STOP;
            }
        } else if (escState == 1) {
            escState = (c == '[') ? 2 : 0;
        } else if (escState == 2) {
            escState = 0;
            if (c == 'A') return CMD_FORWARD;
            if (c == 'B') return CMD_BACKWARD;
            if (c == 'C') return CMD_RIGHT;
            if (c == 'D') return CMD_LEFT;
        }
    }
    return CMD_NONE;
}

void applyLiveMotion() {
    switch (liveMotion) {
        case LIVE_FORWARD:
            setWheelPWM(LIVE_PWM_FORWARD, LIVE_PWM_FORWARD);
            break;
        case LIVE_BACKWARD:
            setWheelPWM(-LIVE_PWM_BACKWARD, -LIVE_PWM_BACKWARD);
            break;
        case LIVE_TURN_LEFT:
            setWheelPWM(-LIVE_PWM_TURN, LIVE_PWM_TURN);
            break;
        case LIVE_TURN_RIGHT:
            setWheelPWM(LIVE_PWM_TURN, -LIVE_PWM_TURN);
            break;
        default:
            setWheelPWM(0, 0);
            break;
    }
}

const char* liveMotionToText(LiveMotion m) {
    if (m == LIVE_FORWARD) return "FORWARD";
    if (m == LIVE_BACKWARD) return "BACKWARD";
    if (m == LIVE_TURN_LEFT) return "TURN_LEFT";
    if (m == LIVE_TURN_RIGHT) return "TURN_RIGHT";
    return "STOP";
}

void emitTelemetry() {
    static unsigned long lastTelemetryMs = 0;
    static unsigned long lastEncSampleMs = 0;
    static long lastEncLeft = 0;
    static long lastEncRight = 0;
    static unsigned long lastImuUpdateMs = 0;
    unsigned long now = millis();

    if (now - lastImuUpdateMs >= 20) {
        telemetryYawRateDps = updateYawAngleAndGetRate();
        lastImuUpdateMs = now;
    }

    if (now - lastTelemetryMs < 100) return;
    float dt = (lastEncSampleMs == 0) ? 0.1f : (float)(now - lastEncSampleMs) / 1000.0f;
    lastTelemetryMs = now;
    lastEncSampleMs = now;

    long encL, encR;
    noInterrupts();
    encL = encLeft;
    encR = encRight;
    interrupts();

    long dL = encL - lastEncLeft;
    long dR = encR - lastEncRight;
    lastEncLeft = encL;
    lastEncRight = encR;

    float rpmL = 0.0f;
    float rpmR = 0.0f;
    float vL = 0.0f;
    float vR = 0.0f;
    if (dt > 1e-6f) {
        float revPerSecL = (dL / leftPPR) / dt;
        float revPerSecR = (dR / rightPPR) / dt;
        rpmL = revPerSecL * 60.0f;
        rpmR = revPerSecR * 60.0f;
        float wheelCircCm = 2.0f * 3.1415926f * 3.25f;
        vL = revPerSecL * wheelCircCm;
        vR = revPerSecR * wheelCircCm;
    }
    float v = 0.5f * (vL + vR);

    Serial.print("TEL,mode=");
    Serial.print(liveMotionToText(liveMotion));
    Serial.print(",yaw=");
    Serial.print(angleYaw, 2);
    Serial.print(",yaw_rate=");
    Serial.print(telemetryYawRateDps, 2);
    Serial.print(",rpm_l=");
    Serial.print(rpmL, 2);
    Serial.print(",rpm_r=");
    Serial.print(rpmR, 2);
    Serial.print(",v_l=");
    Serial.print(vL, 2);
    Serial.print(",v_r=");
    Serial.print(vR, 2);
    Serial.print(",v=");
    Serial.print(v, 2);
    Serial.print(",enc_l=");
    Serial.print(encL);
    Serial.print(",enc_r=");
    Serial.print(encR);
    Serial.print(",pwm_l=");
    Serial.print(telemetryPwmLeft);
    Serial.print(",pwm_r=");
    Serial.println(telemetryPwmRight);
}

// ====== Setup ======
void setup() {
    Serial.begin(115200);
    delay(1000);

    pinMode(PC13, OUTPUT);
    Serial.println("\n==============================");
    Serial.println(" STM32 LIVE REALTIME CONTROL ");
    Serial.println("==============================");

    pinMode(ENC_L_A, INPUT_PULLUP); pinMode(ENC_L_B, INPUT_PULLUP);
    pinMode(ENC_R_A, INPUT_PULLUP); pinMode(ENC_R_B, INPUT_PULLUP);

    lastLeftA = digitalRead(ENC_L_A);
    lastRightA = digitalRead(ENC_R_A);

    attachInterrupt(digitalPinToInterrupt(ENC_L_A), isr_leftA, CHANGE);
    attachInterrupt(digitalPinToInterrupt(ENC_R_A), isr_rightA, CHANGE);

    setupPWM();
    Wire.begin();
    delay(100);
    writeRegister(0x6B, 0x00);
    delay(100);
    writeRegister(0x1C, 0x00);
    writeRegister(0x1B, 0x00);
    writeRegister(0x1A, 0x04);
    delay(10);

    calibrateMPU6050();
    lastIMUTime = millis();
    angleYaw = 0;
    resetYawIntegrationTimestamp();

    Serial.println("Hold key => keep moving.");
    Serial.println("UP/W/F: forward");
    Serial.println("DOWN/S/B: backward");
    Serial.println("LEFT/A/L: turn left continuous");
    Serial.println("RIGHT/D/R: turn right continuous");
    Serial.println("X/SPACE/Q: stop");
    Serial.println();

    liveMotion = LIVE_STOP;
    lastLiveCommandMs = millis();
}

// ====== Main Loop ======
void loop() {
    LiveCommand cmd = readLiveCommand();
    if (cmd != CMD_NONE) {
        lastLiveCommandMs = millis();
        if (cmd == CMD_FORWARD) liveMotion = LIVE_FORWARD;
        else if (cmd == CMD_BACKWARD) liveMotion = LIVE_BACKWARD;
        else if (cmd == CMD_LEFT) liveMotion = LIVE_TURN_LEFT;
        else if (cmd == CMD_RIGHT) liveMotion = LIVE_TURN_RIGHT;
        else liveMotion = LIVE_STOP;
    }

    if (millis() - lastLiveCommandMs > LIVE_COMMAND_TIMEOUT_MS) {
        liveMotion = LIVE_STOP;
    }

    applyLiveMotion();
    emitTelemetry();
    delay(5);
}