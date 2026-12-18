// zerognov-base.cpp — ZeroG-Nov checkout base node (ESP32).
//
// DROP-IN: copy into the repo src/ AND RENAME to base.cpp — the [env:base]
// PlatformIO env builds src/base.cpp. Do the same for the other two files:
//   zerognov-base.cpp  -> src/base.cpp
//   zerognov-agent.cpp -> src/agent.cpp
//   now_link.h         -> src/now_link.h
//   mac.h              -> src/mac.h
// then:
//   pio run -e base  -t upload
//   pio run -e agent -t upload
//
// USB serial  <->  ESP-NOW bridge.  The laptop dashboard talks to this node
// only; robots are never plugged in.  Every robot check is a text request
// relayed over ESP-NOW via now_link.h and the reply is printed back on USB,
// prefixed with the robot id so the dashboard can route it.
//
// Serial grammar (one command per line, 115200 baud)
// -------------------------------------------------------------------------
//   LIST                 -> "ROBOTS 1:Midnight 2:Alpine ..."  (id:name from mac.h)
//   SCAN                 -> broadcast PING, then "<id> PONG" per responder,
//                           then "SCAN DONE"
//   PING <id>            -> "<id> PONG"  |  "<id> TIMEOUT"
//   PINGQ <id>           -> "<id> PONG"  |  "<id> QTIMEOUT"  (fast: 250 ms, no retry)
//   REQ <id> <text...>   -> relay <text> to robot <id>;
//                           "<id> <reply>"  |  "<id> TIMEOUT"
//   ALL <text...>        -> broadcast <text>; "<id> <reply>" per responder,
//                           then "ALL DONE"
//   BASE PING            -> "BASE PONG"
//   BASE MAC             -> "BASE MAC aa:bb:cc:dd:ee:ff"
//   BASE IMU             -> "BASE IMU ax ay az gx gy gz tempC |a| t_ms epoch"  | "BASE IMU FAIL"
//                           (t_ms = base millis() when read; epoch = same instant,
//                           base wall clock, <sec>.<ms>, 0 = clock not set yet)
//   BASE CAL             -> "BASE CAL OK ax ay az gx gy gz"  | "BASE CAL FAIL"
//                           (calibrate the base's own IMU; hold it still)
//   BASE STREAM [ON|OFF] -> "BASE STREAM ON|OFF"  then, while ON, a "BASE IMU ..."
//                           line at ~15 Hz, sampled on core 1 and queued, so a busy relay
//                           delays lines but never drops or mis-times them
//   LINKSTATS [RESET]    -> "LINKSTATS rx=.. txframes=.. txcbfail=.. retx=.. .."
//                           (base's own now_link counters; RESET zeroes them)
//   LINKTEST <id> [count] [intervalMs] [pad]
//                        -> sequential LPING/LPONG round-trips to robot <id>;
//                           streams "LINKTEST PROG .." then "LINKTEST DONE ..":
//                           loss %, RTT min/mean/p50/p90/p95/p99/max (ms),
//                           retransmits, send-cb fails, longest loss streak.
//                           defaults: count 100, interval 20 ms, pad 0
//   TIME SET <epoch>     -> "TIME OK <epoch>"  — set the base wall clock (unix
//                           seconds, from the laptop; "<sec>.<ms>" or "<sec>");
//                           rebroadcast to the fleet as "TIMESET <sec>.<ms>" now
//                           and every ~5 s
//   BASE TIME            -> "BASE TIME <epoch>"  (0 = not set yet)
//
// The robot-side verbs carried inside REQ/ALL (PING, ID?, IMU?, SD?, SDTEST,
// M<n> PULSE <duty> <ms>, BRAKE, STOP, LED TEST, BATT?, SELFTEST, TARE) are
// defined in CHECKOUT_COMMANDS.md and implemented in agent.cpp.
//
// Dual-core: a FreeRTOS "comm" task on core 0 owns now_link + the USB serial
// command channel (so a blocking SCAN / ALL / LINKTEST never stalls anything
// else). The Arduino loop() on core 1 samples the base IMU (queued for the
// comm task to print) and drives the onboard TFT. On the Adafruit Feather
// ESP32-S3 Reverse TFT that screen shows the base |a| in g, big, colour-coded
// by phase (cyan <0.25 g micro-g / green 1 G / yellow >1.4 g hyper-G), m/s2
// small below (a trailing "*" = the value is a moment stale, i.e. the IMU
// is held by a calibration). TFT code compiled only when the board defines TFT_CS.

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <string.h>
#include <strings.h>   // strcasecmp / strncasecmp
#include <stdlib.h>    // qsort (LINKTEST percentiles)
#include <math.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <Preferences.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "now_link.h"
#include "mac.h"

// ---- onboard TFT (Adafruit Feather ESP32-S3 Reverse TFT): shows base |a| ----
#if defined(TFT_CS)
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
static Adafruit_ST7789 tft = Adafruit_ST7789(TFT_CS, TFT_DC, TFT_RST);
static const uint32_t TFT_INTERVAL_MS = 200;   // 5 Hz
static uint32_t lastTft = 0;
#endif

// ---- peer resolver: id 0 -> base, else the mac.h robot registry ----------
static const uint8_t BASE_MAC[6] = MAC_BASE;
static const uint8_t* resolveMac(uint8_t id) {
    if (id == nowlink::NOW_BASE_ID) return BASE_MAC;
    return macFromId(id);
}

// ---- base's own IMU --------------------------------------------------
static Adafruit_MPU6050 mpu;
static bool  imuOk = false;
static Preferences prefs;
static float off_ax = 0, off_ay = 0, off_az = 0, off_gx = 0, off_gy = 0, off_gz = 0;
// The MPU is sampled from core-1 loop() and calibrated from core-0 commTask:
// this keeps the two from talking over each other on I2C.
static SemaphoreHandle_t imuMtx = nullptr;

// Calibrate the base IMU: hold the base still (any orientation). Removes only
// the sensor bias (mean minus a same-direction gravity vector), so afterwards
// |a| reads ~9.81 m/s2 at rest and each axis shows its true gravity component.
static void baseCal() {
    if (!imuOk) { Serial.println("BASE CAL FAIL"); return; }
    xSemaphoreTake(imuMtx, portMAX_DELAY);    // sampling pauses for the ~1 s this takes
    const int N = 200;
    double sax = 0, say = 0, saz = 0, sgx = 0, sgy = 0, sgz = 0;
    for (int i = 0; i < N; i++) {
        sensors_event_t a, g, t;
        mpu.getEvent(&a, &g, &t);
        sax += a.acceleration.x; say += a.acceleration.y; saz += a.acceleration.z;
        sgx += g.gyro.x; sgy += g.gyro.y; sgz += g.gyro.z;
        delay(5);
    }
    float mx = sax / N, my = say / N, mz = saz / N;
    float mag = sqrtf(mx * mx + my * my + mz * mz);
    const float G = 9.80665f;
    if (mag > 1.0f) {
        off_ax = mx - mx / mag * G;
        off_ay = my - my / mag * G;
        off_az = mz - mz / mag * G;
    } else {
        off_ax = off_ay = off_az = 0;
    }
    off_gx = sgx / N; off_gy = sgy / N; off_gz = sgz / N;
    xSemaphoreGive(imuMtx);
    prefs.begin("bimu", false);
    prefs.putFloat("ax", off_ax); prefs.putFloat("ay", off_ay); prefs.putFloat("az", off_az);
    prefs.putFloat("gx", off_gx); prefs.putFloat("gy", off_gy); prefs.putFloat("gz", off_gz);
    prefs.end();
    Serial.printf("BASE CAL OK %.3f %.3f %.3f %.4f %.4f %.4f\n",
                  off_ax, off_ay, off_az, off_gx, off_gy, off_gz);
}

// ---- request timeouts ---------------------------------------------------
// SDTEST / LED TEST / motor pulses / SELFTEST run synchronously on the robot
// and only then reply, so the relay has to wait them out.
static const uint32_t REQ_TIMEOUT_MS  = 2600;
static const uint32_t PING_TIMEOUT_MS = 700;
static const uint32_t SCAN_WINDOW_MS  = 500;    // discovery ping (robots answer a broadcast in <30 ms)
static const uint32_t ALL_WINDOW_MS   = 3200;   // ALL <verb> fallback — anything not sized in allWindowMs()
static const uint32_t ALL_WINDOW_FAST_MS = 500; // instant acks / reads, no physical action to wait out
static const uint32_t ALL_REPLY_MARGIN_MS = 600; // after a timed action: time for every robot's reply to land

// ---- base IMU streaming ------------------------------------------------
static bool     baseStream = false;
static const uint32_t STREAM_INTERVAL_MS = 66;   // ~15 Hz

// ---- base IMU sampling ---------------------------------------------------
// Sampled on core-1 loop(), NOT in commTask: commTask blocks for up to
// several seconds relaying an ALL / SCAN / LINKTEST, and sampling there left
// matching holes in the recorded aircraft reference. Each stream sample is
// stamped with millis() when read and queued; commTask prints the queue when
// it is free, so a busy relay only DELAYS lines, it never loses or mis-times
// them. The line carries the sample's own base-clock epoch.
struct BSample { uint32_t ms; float ax, ay, az, gx, gy, gz, temp, mag; };
static const uint16_t BQ_N = 256;                 // ~17 s at 15 Hz
static BSample  bq[BQ_N];
static uint16_t bqHead = 0, bqTail = 0;           // push at head (core 1), pop at tail (core 0)
static uint32_t bqDrops = 0;
static portMUX_TYPE bqMux = portMUX_INITIALIZER_UNLOCKED;
static void bqPush(const BSample& s) {
    portENTER_CRITICAL(&bqMux);
    uint16_t n = (uint16_t)((bqHead + 1) % BQ_N);
    if (n == bqTail) bqDrops++;                   // full: keep what's queued, drop this one
    else { bq[bqHead] = s; bqHead = n; }
    portEXIT_CRITICAL(&bqMux);
}
static bool bqPop(BSample& s) {
    portENTER_CRITICAL(&bqMux);
    bool ok = bqTail != bqHead;
    if (ok) { s = bq[bqTail]; bqTail = (uint16_t)((bqTail + 1) % BQ_N); }
    portEXIT_CRITICAL(&bqMux);
    return ok;
}

// latest sample, for the TFT and one-shot "BASE IMU" (written core 1, read anywhere)
static BSample latest = {};
static volatile uint32_t g_imuMs = 0;             // millis() of the last sample

// ---- wall clock: epoch from the laptop, rebroadcast to the fleet -------
// Kept in milliseconds. It used to be whole seconds re-derived as
// epoch - millis()/1000 on every set, so each resync moved it by up to a
// second and robot epochs jumped (even backwards) mid-run. The laptop now
// sends "TIME SET <sec>.<ms>" and the fleet gets "TIMESET <sec>.<ms>"; a
// plain integer (older laptop code) still parses, and older robot firmware
// reads the integer part of the new format.
static int64_t  baseEpoch0Ms = 0;  // epoch ms at millis()==0; 0 => unset
static uint64_t baseNowMsAt(uint32_t ms) { return baseEpoch0Ms ? (uint64_t)(baseEpoch0Ms + (int64_t)ms) : 0; }
static uint64_t baseNowMs() { return baseNowMsAt(millis()); }
static uint32_t baseNow()   { return (uint32_t)(baseNowMs() / 1000); }
// "<sec>.<mmm>", or "0" when unset
static const char* fmtEpoch(char* b, size_t n, uint64_t ms) {
    if (!ms) snprintf(b, n, "0");
    else     snprintf(b, n, "%lu.%03u", (unsigned long)(ms / 1000), (unsigned)(ms % 1000));
    return b;
}
static uint32_t lastTimeBcast = 0;
static const uint32_t TIME_BCAST_MS = 5000;
static void bcastTime() {
    if (!baseEpoch0Ms) return;
    char e[24], b[32];
    snprintf(b, sizeof(b), "TIMESET %s", fmtEpoch(e, sizeof(e), baseNowMs()));
    nowlink::broadcastText(b);
}

// ---- safety gate relay (safety-filtering branch) ------------------------
// The laptop's safety filter writes "SAFETY <maskhex>" over USB at the 10 Hz
// control rate (bit id-1 set = robot id may thrust). Each line goes out to
// the fleet as a broadcast "SGATE <seq> <maskhex>", and the latest mask is
// re-broadcast every SAFETY_REBCAST_MS while fresh so one dropped frame
// cannot trip a robot's deadman. When the laptop goes quiet for
// SAFETY_FRESH_MS the relay STOPS on purpose: the robots' own deadman then
// coasts anyone still gated — a stale mask must never keep motors alive.
static uint32_t safetySeq  = 0;
static uint32_t safetyMask = 0;
static uint32_t safetyRxMs = 0;   // millis() of the last laptop SAFETY line; 0 = never
static uint32_t safetyTxMs = 0;
static const uint32_t SAFETY_FRESH_MS   = 1000;
static const uint32_t SAFETY_REBCAST_MS = 200;
static void bcastSafety() {
    char b[32];
    snprintf(b, sizeof(b), "SGATE %lu %lX",
             (unsigned long)++safetySeq, (unsigned long)safetyMask);
    nowlink::broadcastText(b);
    safetyTxMs = millis();
}

// ---- ESP-NOW text handler: robot -> base messages ----------------------
static void onText(uint8_t src, const char* line, char* reply, uint16_t cap) {
    if (strcmp(line, "PING") == 0) snprintf(reply, cap, "PONG");
    else if (strcmp(line, "TIME?") == 0 && baseEpoch0Ms) {
        char e[24];
        snprintf(reply, cap, "TIMESET %s", fmtEpoch(e, sizeof(e), baseNowMs()));   // robot boot sync
    }
    else if (strncmp(line, "ISTREAM ", 8) == 0 || strncmp(line, "RUN ", 4) == 0 ||
             strncmp(line, "CFGSTAT ", 8) == 0)
        Serial.printf("%u %s\n", src, line);      // robot IMU stream / run events / boot status -> USB
}

// ---- SCAN / ALL reply printer -----------------------------------------
static void onScanReply(uint8_t srcId, const char* line) {
    Serial.printf("%u %s\n", srcId, line);
}

// ---- helpers ---------------------------------------------------------
// How long ALL <verb> collects replies. The base can't know when the last robot
// has answered, so the window is pure waiting — and a flat 3.2 s for every verb
// made the fleet test crawl (a 0.9 s motor pulse still cost 3.2 s). Size it to
// what the verb physically does on the robot, plus a reply margin.
static uint32_t allWindowMs(const char* p) {
    int n, duty, ms;
    if (sscanf(p, "M%d PULSE %d %d", &n, &duty, &ms) == 3)
        return (uint32_t)constrain(ms, 1, 2000) + ALL_REPLY_MARGIN_MS;   // same clamp as the robot
    if (!strncasecmp(p, "LED TEST", 8)) return 1350 + ALL_REPLY_MARGIN_MS;   // 3 x 450 ms
    if (!strncasecmp(p, "LED SHOW", 8)) return 1200 + ALL_REPLY_MARGIN_MS;
    if (!strcasecmp(p, "SDTEST"))       return 900  + ALL_REPLY_MARGIN_MS;   // small file, usually <100 ms
    static const char* const FAST[] = { "ARM", "DISARM", "GO", "ABORT", "CFGSTAT", "STOP",
                                        "PING", "CFG", "BRIGHT", "IMU?", "ID?", "SD?",
                                        "BATT?", "TIME?", "BENCH", "DRIFT", "M" };
    char verb[16];
    size_t vlen = strcspn(p, " ");
    if (vlen >= sizeof(verb)) vlen = sizeof(verb) - 1;
    memcpy(verb, p, vlen); verb[vlen] = 0;
    for (const char* f : FAST) if (!strcasecmp(verb, f)) return ALL_WINDOW_FAST_MS;
    return ALL_WINDOW_MS;   // SELFTEST, SDINFO, TARE, … — not worth sizing individually
}

static void printRobotList() {
    // "ROBOTS 1:Midnight 2:Alpine ..."  — id:name tokens (names from mac.h)
    Serial.print("ROBOTS");
    for (int i = 0; i < ROBOT_COUNT; i++)
        Serial.printf(" %u:%s", robotList[i].id, robotList[i].name);
    Serial.println();
}

// Read the base MPU6050 once (offsets applied) and publish it as `latest`.
// Called from core-1 loop() only; false while a calibration holds the IMU.
static bool readImu(BSample& s) {
    if (!imuOk || xSemaphoreTake(imuMtx, 0) != pdTRUE) return false;
    sensors_event_t a, g, t;
    mpu.getEvent(&a, &g, &t);
    xSemaphoreGive(imuMtx);
    s.ms = millis();
    s.ax = a.acceleration.x - off_ax; s.ay = a.acceleration.y - off_ay; s.az = a.acceleration.z - off_az;
    s.gx = g.gyro.x - off_gx; s.gy = g.gyro.y - off_gy; s.gz = g.gyro.z - off_gz;
    s.temp = t.temperature;
    s.mag = sqrtf(s.ax * s.ax + s.ay * s.ay + s.az * s.az);
    latest = s; g_imuMs = s.ms;
    return true;
}
// BASE IMU <ax> <ay> <az> <gx> <gy> <gz> <tempC> <|a| m/s2> <t_ms> <epoch>
// t_ms = base millis() when the sample was READ; epoch = the same instant on
// the base wall clock (<sec>.<ms>, 0 until the laptop has set it) — the clock
// the robots are synced to. The first 8 fields are unchanged, so older
// readers still work. Printed from commTask (core 0) only, so lines never
// interleave with relay replies.
static void printImuLine(const BSample& s) {
    char e[24];
    Serial.printf("BASE IMU %.3f %.3f %.3f %.4f %.4f %.4f %.1f %.3f %lu %s\n",
                  s.ax, s.ay, s.az, s.gx, s.gy, s.gz, s.temp, s.mag,
                  (unsigned long)s.ms, fmtEpoch(e, sizeof(e), baseNowMsAt(s.ms)));
}
static void printLatestImu() {
    if (!imuOk || !g_imuMs) { Serial.println("BASE IMU FAIL"); return; }
    BSample s = latest;
    printImuLine(s);
}

// ---- onboard TFT: big base |a| readout + parabola phase ----------------
#if defined(TFT_CS)
static void tftInit() {
#ifdef TFT_I2C_POWER
    pinMode(TFT_I2C_POWER, OUTPUT); digitalWrite(TFT_I2C_POWER, HIGH);   // display rail
    delay(10);
#endif
    tft.init(135, 240);
    tft.setRotation(3);   // landscape, flipped 180° from 1 to suit how the base is mounted
    tft.fillScreen(ST77XX_BLACK);
#ifdef TFT_BACKLITE
    pinMode(TFT_BACKLITE, OUTPUT); digitalWrite(TFT_BACKLITE, HIGH);
#endif
    tft.setTextColor(ST77XX_WHITE, ST77XX_BLACK);
    tft.setTextSize(2);
    tft.setCursor(6, 8);
    tft.print("ZeroG base  |a| (g)");
}

// Runs on core-1 loop(); reads only the shared snapshot (no I2C, no now_link),
// so it stays smooth while commTask is busy relaying to the fleet.
static void tftUpdate() {
    if (!imuOk) {
        tft.setTextColor(ST77XX_RED, ST77XX_BLACK);
        tft.setTextSize(4); tft.setCursor(10, 55); tft.print("IMU FAIL ");
        return;
    }
    float ms2 = latest.mag;
    float mag = ms2 / 9.80665f;                    // g
    bool  stale = (millis() - g_imuMs) > 1200;     // IMU held by a calibration

    uint16_t col; const char* phase;
    if      (mag < 0.25f) { col = ST77XX_CYAN;   phase = "MICRO-G"; }
    else if (mag > 1.40f) { col = ST77XX_YELLOW; phase = "HYPER-G"; }
    else                  { col = ST77XX_GREEN;  phase = "1 G    "; }
    if (stale) col = ST77XX_WHITE;                 // greyed number = value is a moment old

    char b[24];
    tft.setTextColor(col, ST77XX_BLACK);          // opaque bg -> overwrite, no flicker
    tft.setTextSize(6);
    tft.setCursor(10, 46);
    snprintf(b, sizeof(b), "%5.2f", mag);         // fixed width: " 0.03" / " 1.00" / "12.34"
    tft.print(b);

    tft.setTextColor(ST77XX_WHITE, ST77XX_BLACK);
    tft.setTextSize(2);
    tft.setCursor(10, 112);
    snprintf(b, sizeof(b), "%-8s %5.1f m/s2 %s", phase, ms2, stale ? "*" : " ");
    tft.print(b);
}
#else
static void tftInit()  {}
static void tftUpdate() {}
#endif

// ---- link diagnostics: LINKSTATS / LINKTEST --------------------------
static uint16_t s_rttBuf[2000];   // per-attempt RTT (ms) for one LINKTEST run

static int rttCmp(const void* a, const void* b) {
    return (int)(*(const uint16_t*)a) - (int)(*(const uint16_t*)b);
}

static void printLinkStats(const char* tag) {
    nowlink::Stats st = nowlink::stats();
    Serial.printf("%s rx=%lu txframes=%lu txcbfail=%lu retx=%lu relfail=%lu "
                  "ringdrop=%lu maxwait=%lu heap=%lu\n",
                  tag,
                  (unsigned long)st.rxFrames, (unsigned long)st.txFrames,
                  (unsigned long)st.txSendCbFail, (unsigned long)st.txRetransmit,
                  (unsigned long)st.reliableFail, (unsigned long)st.rxRingDrop,
                  (unsigned long)st.maxTxWaitMs,
                  (unsigned long)ESP.getFreeHeap());
}

// LINKTEST <id> [count] [intervalMs] [pad] — raw single-shot round-trips (no
// now_link retransmit) so loss and latency are measured, not masked.
static void doLinkTest(const char* args) {
    int id = 0, count = 100, interval = 20, pad = 0;
    int k = sscanf(args, "%d %d %d %d", &id, &count, &interval, &pad);
    if (k < 1 || id <= 0 || !macFromId((uint8_t)id)) {
        Serial.println("LINKTEST ERR bad id");
        return;
    }
    if (count < 1)       count = 1;
    if (count > 2000)    count = 2000;      // s_rttBuf cap -> exact percentiles
    if (interval < 0)    interval = 0;
    if (interval > 2000) interval = 2000;
    if (pad < 0)         pad = 0;
    if (pad > 180)       pad = 180;

    nowlink::resetStats();
    Serial.printf("LINKTEST START id=%d count=%d interval=%d pad=%d\n",
                  id, count, interval, pad);

    int recv = 0, lost = 0, consec = 0, maxConsec = 0;
    uint32_t rttSum = 0, rttMin = 0xFFFFFFFFUL, rttMax = 0;
    char msg[210];
    char rep[nowlink::NOW_PAYLOAD_MAX + 1];
    uint32_t tProg = millis();

    for (int i = 0; i < count; i++) {
        int hn = snprintf(msg, sizeof(msg), "LPING %d %d ", i, pad);
        if (hn < 0) hn = 0;
        int room = (int)sizeof(msg) - 1 - hn;
        int p = pad < room ? pad : room;
        for (int j = 0; j < p; j++) msg[hn + j] = 'x';
        msg[hn + p] = 0;

        uint32_t t0 = micros();
        int n = nowlink::requestText((uint8_t)id, msg, rep, sizeof(rep), 150, 0);
        uint32_t dtus = micros() - t0;

        if (n >= 0 && strncmp(rep, "LPONG", 5) == 0) {
            uint32_t ms = dtus / 1000;
            if (ms > 0xFFFF) ms = 0xFFFF;
            s_rttBuf[recv++] = (uint16_t)ms;
            rttSum += ms;
            if (ms < rttMin) rttMin = ms;
            if (ms > rttMax) rttMax = ms;
            consec = 0;
        } else {
            lost++;
            if (++consec > maxConsec) maxConsec = consec;
        }

        if (millis() - tProg >= 1000) {
            tProg = millis();
            Serial.printf("LINKTEST PROG sent=%d recv=%d lost=%d\n", i + 1, recv, lost);
        }
        if (interval > 0) delay(interval);
        nowlink::poll();
    }

    uint32_t mean = 0, p50 = 0, p90 = 0, p95 = 0, p99 = 0;
    if (recv > 0) {
        qsort(s_rttBuf, recv, sizeof(uint16_t), rttCmp);
        mean = rttSum / (uint32_t)recv;
        p50 = s_rttBuf[(recv - 1) * 50 / 100];
        p90 = s_rttBuf[(recv - 1) * 90 / 100];
        p95 = s_rttBuf[(recv - 1) * 95 / 100];
        p99 = s_rttBuf[(recv - 1) * 99 / 100];
    } else {
        rttMin = 0;
    }

    nowlink::Stats st = nowlink::stats();
    float loss = 100.0f * (float)lost / (float)count;
    Serial.printf("LINKTEST DONE id=%d sent=%d recv=%d lost=%d loss=%.2f "
                  "rtt_ms min=%lu mean=%lu p50=%lu p90=%lu p95=%lu p99=%lu max=%lu "
                  "retx=%lu txcbfail=%lu ringdrop=%lu relfail=%lu maxconsec=%d\n",
                  id, count, recv, lost, loss,
                  (unsigned long)rttMin, (unsigned long)mean, (unsigned long)p50,
                  (unsigned long)p90, (unsigned long)p95, (unsigned long)p99,
                  (unsigned long)rttMax,
                  (unsigned long)st.txRetransmit, (unsigned long)st.txSendCbFail,
                  (unsigned long)st.rxRingDrop, (unsigned long)st.reliableFail,
                  maxConsec);
}

static void handleLine(char* s) {
    // trim leading spaces
    while (*s == ' ') s++;
    if (!*s) return;

    if (strcasecmp(s, "LIST") == 0) { printRobotList(); return; }

    if (strcasecmp(s, "LINKSTATS") == 0)       { printLinkStats("LINKSTATS"); return; }
    if (strcasecmp(s, "LINKSTATS RESET") == 0) { nowlink::resetStats(); Serial.println("LINKSTATS RESET OK"); return; }
    if (strncasecmp(s, "LINKTEST ", 9) == 0)   { doLinkTest(s + 9); return; }

    if (strncasecmp(s, "TIME SET ", 9) == 0) {
        double e = strtod(s + 9, nullptr);          // "<sec>" or "<sec>.<ms>"
        baseEpoch0Ms = e > 0 ? (int64_t)llround(e * 1000.0) - (int64_t)millis() : 0;
        char b[24];
        Serial.printf("TIME OK %s\n", fmtEpoch(b, sizeof(b), baseNowMs()));
        bcastTime();                       // push to the fleet immediately
        return;
    }

    if (strcasecmp(s, "SCAN") == 0) {
        nowlink::scanText("PING", SCAN_WINDOW_MS, onScanReply);
        Serial.println("SCAN DONE");
        return;
    }

    if (strncasecmp(s, "BASE", 4) == 0 && (s[4] == ' ' || s[4] == 0)) {
        char* arg = s + 4; while (*arg == ' ') arg++;
        if      (strcasecmp(arg, "PING") == 0) Serial.println("BASE PONG");
        else if (strcasecmp(arg, "MAC")  == 0) Serial.printf("BASE MAC %s\n", WiFi.macAddress().c_str());
        else if (strcasecmp(arg, "IMU")  == 0) printLatestImu();
        else if (strcasecmp(arg, "CAL")  == 0) baseCal();
        else if (strcasecmp(arg, "TIME") == 0) { char b[24]; Serial.printf("BASE TIME %s\n", fmtEpoch(b, sizeof(b), baseNowMs())); }
        else if (strncasecmp(arg, "STREAM", 6) == 0) {
            const char* p = arg + 6; while (*p == ' ') p++;
            bool wantOn = (strncasecmp(p, "OFF", 3) != 0);   // "STREAM"/"STREAM ON" -> on
            if (wantOn && !imuOk) {
                Serial.println("BASE STREAM FAIL no imu");
            } else {
                baseStream = wantOn;
                Serial.printf("BASE STREAM %s\n", baseStream ? "ON" : "OFF");
            }
        }
        else Serial.println("ERR bad BASE arg");
        return;
    }

    if (strncasecmp(s, "PING ", 5) == 0) {
        int id = atoi(s + 5);
        if (id <= 0 || !macFromId((uint8_t)id)) { Serial.printf("%d ERR unknown id\n", id); return; }
        char rep[64];
        int n = nowlink::requestText((uint8_t)id, "PING", rep, sizeof(rep), PING_TIMEOUT_MS, 2);
        Serial.printf("%d %s\n", id, n < 0 ? "TIMEOUT" : rep);
        return;
    }

    // quick liveness probe: short timeout, no retry -> "<id> PONG" | "<id> QTIMEOUT"
    if (strncasecmp(s, "PINGQ ", 6) == 0) {
        int id = atoi(s + 6);
        if (id <= 0 || !macFromId((uint8_t)id)) { Serial.printf("%d ERR unknown id\n", id); return; }
        char rep[16];
        int n = nowlink::requestText((uint8_t)id, "PING", rep, sizeof(rep), 250, 0);
        Serial.printf("%d %s\n", id, n < 0 ? "QTIMEOUT" : rep);
        return;
    }

    if (strncasecmp(s, "REQ ", 4) == 0) {
        char* p = s + 4; while (*p == ' ') p++;
        int id = atoi(p);
        while (*p && *p != ' ') p++;      // skip id
        while (*p == ' ') p++;            // to the verb
        if (id <= 0 || !macFromId((uint8_t)id)) { Serial.printf("%d ERR unknown id\n", id); return; }
        if (!*p) { Serial.printf("%d ERR empty request\n", id); return; }
        char rep[nowlink::NOW_PAYLOAD_MAX + 1];
        int n = nowlink::requestText((uint8_t)id, p, rep, sizeof(rep), REQ_TIMEOUT_MS, 1);
        Serial.printf("%d %s\n", id, n < 0 ? "TIMEOUT" : rep);
        return;
    }

    if (strncasecmp(s, "ALL ", 4) == 0) {
        char* p = s + 4; while (*p == ' ') p++;
        if (!*p) { Serial.println("ERR empty request"); return; }
        char verb[16];
        size_t vlen = strcspn(p, " ");
        if (vlen >= sizeof(verb)) vlen = sizeof(verb) - 1;
        memcpy(verb, p, vlen); verb[vlen] = 0;
        uint32_t win = allWindowMs(p);
        // A broadcast is fire-and-forget: no ACK, no retransmit, and motors
        // running nearby make a dropped frame likely. That is fine for a status
        // poll and not fine for the verbs that stop hardware, so those go out
        // three times. All of them are idempotent, so duplicates cost nothing.
        if (!strcasecmp(verb, "STOP") || !strcasecmp(verb, "BRAKE") ||
            !strcasecmp(verb, "ABORT")) {
            nowlink::broadcastText(p); delay(25);
            nowlink::broadcastText(p); delay(25);
        }
        nowlink::scanText(p, win, onScanReply);
        Serial.println("ALL DONE");
        return;
    }

    // SAFETY <maskhex> | SAFETY OFF | SAFETY?  (safety-filtering branch)
    if (strncasecmp(s, "SAFETY", 6) == 0 && (s[6] == ' ' || s[6] == 0 || s[6] == '?')) {
        const char* a = s + 6;
        if (*a == '?') {
            Serial.printf("SAFETY %lX age_ms=%lu seq=%lu\n", (unsigned long)safetyMask,
                          safetyRxMs ? (unsigned long)(millis() - safetyRxMs) : 0,
                          (unsigned long)safetySeq);
            return;
        }
        while (*a == ' ') a++;
        if (!strcasecmp(a, "OFF")) {   // end the stream: one all-coast frame, then
            safetyMask = 0;            // silence — gated robots coast on their deadman
            safetyRxMs = 0;
            bcastSafety();
            Serial.println("SAFETY OFF");
            return;
        }
        char* end;
        unsigned long m = strtoul(a, &end, 16);
        if (end == a) { Serial.println("SAFETY ERR bad mask"); return; }
        safetyMask = m;
        safetyRxMs = millis();
        bcastSafety();
        Serial.printf("SAFETY OK %lu %lX\n", (unsigned long)safetySeq, (unsigned long)safetyMask);
        return;
    }

    Serial.println("ERR bad command");
}

// ── comms task (core 0) ───────────────────────────────────────────────
// Owns now_link and the USB serial command channel. handleLine() here may
// block for seconds on SCAN / ALL / LINKTEST — that's fine, it only blocks
// this task; loop()/the TFT keep running on core 1.
static void commTask(void*) {
    static char buf[nowlink::NOW_PAYLOAD_MAX + 1];
    uint16_t len = 0;

    for (;;) {
        nowlink::poll();

        while (Serial.available()) {
            char c = (char)Serial.read();
            if (c == '\n' || c == '\r') {
                if (len) { buf[len] = 0; handleLine(buf); len = 0; }
            } else if (len < sizeof(buf) - 1 && (c == ' ' || isprint((unsigned char)c))) {
                buf[len++] = c;
            }
        }

        // stream samples queued by loop(); a few per pass so a backlog after a
        // long relay drains without holding up the next command
        {
            BSample s;
            for (int i = 0; i < 6 && bqPop(s); i++) printImuLine(s);
        }

        uint32_t now = millis();
        if (baseEpoch0Ms && now - lastTimeBcast >= TIME_BCAST_MS) {
            lastTimeBcast = now;
            bcastTime();                 // fleet wall-clock sync, ~0.2 Hz
        }

        // safety-gate keepalive: re-broadcast the latest fresh mask so a
        // single dropped SGATE frame can't coast the fleet; quiet laptop
        // (> SAFETY_FRESH_MS) stops this and the robots' deadman takes over
        if (safetyRxMs && now - safetyRxMs < SAFETY_FRESH_MS &&
            now - safetyTxMs >= SAFETY_REBCAST_MS)
            bcastSafety();

        vTaskDelay(1);   // ~1 ms
    }
}

void setup() {
    Serial.begin(115200);
    delay(200);
    WiFi.mode(WIFI_STA);

    imuMtx = xSemaphoreCreateMutex();
    Wire.begin();
    imuOk = mpu.begin(0x69) || mpu.begin(0x68);
    if (imuOk) {
        mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
        mpu.setGyroRange(MPU6050_RANGE_500_DEG);
        mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
    }

    tftInit();
    tftUpdate();

    prefs.begin("bimu", false);   // read-write so a fresh NVS doesn't log nvs_open NOT_FOUND
    off_ax = prefs.getFloat("ax", 0); off_ay = prefs.getFloat("ay", 0);
    off_az = prefs.getFloat("az", 0); off_gx = prefs.getFloat("gx", 0);
    off_gy = prefs.getFloat("gy", 0); off_gz = prefs.getFloat("gz", 0);
    prefs.end();

    if (!nowlink::begin(nowlink::NOW_BASE_ID, resolveMac)) {
        Serial.printf("ERR now_link: %s\n", nowlink::lastError());
    }
    nowlink::onText(onText);

    // pre-register every known robot so the first request has no add_peer stall
    for (int i = 0; i < ROBOT_COUNT; i++)
        nowlink::sendText(robotList[i].id, "", /*reliable=*/false);

    Serial.println("=== ZeroG-Nov checkout base ===");
    Serial.printf("BASE MAC %s\n", WiFi.macAddress().c_str());
    Serial.printf("IMU %s\n", imuOk ? "OK" : "FAIL");
    Serial.println("cmds: LIST | SCAN | PING <id> | REQ <id> <verb> | ALL <verb> | BASE PING|MAC|IMU|CAL|STREAM|TIME | LINKTEST <id> [n] [ms] [pad] | LINKSTATS [RESET] | TIME SET <epoch> | SAFETY <maskhex>|OFF|?");
    printRobotList();

    // Everything that can block on the fleet runs here, off the Arduino loop().
    xTaskCreatePinnedToCore(commTask, "comm", 8192, nullptr, 1, nullptr, 0);   // core 0
}

// core-1 loop(): base IMU sampling + the onboard TFT. Never touches now_link
// or Serial, so both keep their rate even while commTask is mid-SCAN /
// mid-ALL / mid-LINKTEST.
void loop() {
    static uint32_t lastSample = 0;
    uint32_t now = millis();
    uint32_t every = baseStream ? STREAM_INTERVAL_MS : 150;   // keep the TFT fresh when not streaming
    if (imuOk && now - lastSample >= every) {
        // hold the cadence (a slow TFT draw doesn't push every later sample back),
        // but never try to catch up a backlog in a burst
        lastSample = (now - lastSample < 2 * every) ? lastSample + every : now;
        BSample s;
        if (readImu(s) && baseStream) bqPush(s);
    }
#if defined(TFT_CS)
    if (millis() - lastTft >= TFT_INTERVAL_MS) {
        lastTft = millis();
        tftUpdate();
    }
#endif
    delay(2);
}
