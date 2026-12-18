// agent.cpp — ZeroG-Nov checkout responder (XIAO ESP32-S3).  build: pio run -e agent
//
// Canonical copy: experiments/ZeroG-Nov/zerognov-agent.cpp
// (with zerognov-base.cpp -> src/base.cpp and now_link.h -> src/now_link.h).

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <FastLED.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Preferences.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>
#include <esp_system.h>
#include <ctype.h>
#include "now_link.h"
#include "mac.h"

// ---- pins / config (matches dt_firmware/dt_agent.cpp) -------------------
#define LED_PIN     41
#define NUM_LEDS     7
// strip layout (index 0 = bottom). A status LED is ALWAYS lit so a powered
// robot is obvious even with everything else failed:
//   6 (top) = alive   -> white, always on while firmware runs
//   5       = IMU      -> green ok / red fail
//   4       = SD       -> green ok / red fail
//   3       = next drop -> yellow ready (it fires) / orange running / magenta
//             armed but in the gapms lockout (ignored) / off disarmed
//             (see expReady())
//   0,1,2   = motors M1/M2/M3 running -> blue while driven, off when stopped
#define LED_ALIVE  6
#define LED_IMU    5
#define LED_SD     4
#define LED_ARMED  3
#define LED_BRIGHT  20   // compiled default; BRIGHT <n> overrides it, persisted in NVS
#define SD_CS       21

#define M1_IN1  D0
#define M1_IN2  D1
#define M2_IN1  D2
#define M2_IN2  D3
#define M3_IN1  D6
#define M3_IN2  D7
#define PWM_FREQ 1000
#define PWM_RES     8
enum { CH_M1A, CH_M1B, CH_M2A, CH_M2B, CH_M3A, CH_M3B };

// Battery sense: set to an ADC pin wired to a /2 divider off the pack.
// Leave as -1 if not wired -> BATT? answers "BATT NA".
#define BATT_PIN     -1
#define BATT_DIV_RATIO 2.0f
#define BATT_FULL_V   4.0f   // 3x AA NiMH, fresh
#define BATT_EMPTY_V  3.0f

// ---- state -----------------------------------------------------------
static CRGB            leds[NUM_LEDS];
static Adafruit_MPU6050 mpu;
static Preferences     prefs;
static bool  imuOk = false, sdOk = false;
static bool  motorOn[3] = { false, false, false };
static int16_t motorCmd[3] = { 0, 0, 0 };   // last commanded PWM per motor — logged with every sample
static uint8_t ledBright      = LED_BRIGHT; // live strip brightness
static uint8_t ledBrightSaved = LED_BRIGHT; // what NVS holds — i.e. what it boots at
static uint8_t myId = 0;
static float off_ax = 0, off_ay = 0, off_az = 0, off_gx = 0, off_gy = 0, off_gz = 0;

// ---- peer resolver: only need the base (id 0) for replies --------------
static const uint8_t BASE_MAC[6] = MAC_BASE;
static const uint8_t* resolveMac(uint8_t id) {
    if (id == nowlink::NOW_BASE_ID) return BASE_MAC;
    return macFromId(id);
}

// ═══ flight-experiment config + autonomy (docs/robot-autonomy-design.md) ═══
// Slice 1: config storage + time. The IDLE/ARMED/RUNNING state machine that
// consumes this and the on-board logging come in slice 2.
struct Step { int16_t m1, m2, m3; uint16_t ms; };   // set all three motors, hold ms
static const uint8_t MAX_STEPS = 8;
// A step motor value of STEP_RND ("R" on the wire) means "random": each motor
// marked R gets its own speed drawn uniformly from its range, redrawn every
// time the step list starts over, so one parabola sweeps many speeds. The
// flywheels (M1, M2) share one range and the thruster (M3) has its own, since
// it usually wants much lower speeds. The speed actually used is in the
// m1/m2/m3 columns of every logged sample. "-R" (STEP_RNDN) is the same draw,
// spun the other way — how the dashboard's "reverse" sends a random motor.
static const int16_t STEP_RND  =  32767;    // outside -255..255, so never a real speed
static const int16_t STEP_RNDN = -32767;
static bool isRnd(int16_t m) { return m == STEP_RND || m == STEP_RNDN; }
static uint8_t rndLo  = 100, rndHi  = 200;  // flywheels: CFG rnd=lo:hi   } kept beside
static uint8_t rndTLo =  50, rndTHi = 150;  // thruster:  CFG rndt=lo:hi  } ExpCfg in NVS
static int16_t rndNow[3] = { 0, 0, 0 };     // this loop's draw for M1..M3

struct ExpCfg {
    uint32_t seq;        // monotonic config version
    float    enter;      // g — microgravity entry threshold (|a| below this)
    float    exit;       // g — exit threshold (|a| back above this; hysteresis, > enter)
    uint16_t nin;        // trigger debounce — consecutive samples < enter to trigger
    uint16_t nout;       // end debounce — consecutive samples > exit to end early
    uint32_t maxms;      // max run time — hard safety cap on RUN duration
    uint32_t gapms;      // re-trigger lockout after a run
    uint16_t reps;       // times to run the step list; 0 = loop until the run ends
    uint8_t  rearm;      // 1 = stay armed after a normal run (fire on every drop)
    uint8_t  nSteps;
    Step     steps[MAX_STEPS];
};
static const float G_MS2 = 9.80665f;   // |a| in the IMU is m/s^2; cfg thresholds are g

// compiled default = the "Test peripherals" motor sweep, looped:
// M1 for 2 s, 1 s gap, M2 for 2 s, 1 s gap, M3 for 2 s, 1 s gap  (duty 150)
// nin/nout kept small so a ~0.4 s drop test also triggers it.
static ExpCfg cfg = {
    /*seq*/   0,
    /*enter*/ 0.25f, /*exit*/ 0.40f,
    /*nin*/   5,     /*nout*/ 8,
    /*maxms*/ 25000, /*gapms*/ 1000,   // ~a full parabola; nout ends it sooner
    /*reps*/  0,     /*rearm*/ 1,     // re-arm after every run: a robot that never got a CFG
                                       // must still fire on every parabola, dashboard or not
    /*nSteps*/ 6,
    { { 150, 0, 0, 2000 }, { 0, 0, 0, 1000 },
      { 0, 150, 0, 2000 }, { 0, 0, 0, 1000 },
      { 0, 0, 150, 2000 }, { 0, 0, 0, 1000 } }
};

// Which program (dashboard preset) the config came from — "sweep", "custom", …
// Kept beside ExpCfg rather than in it, so adding it didn't change the struct
// size and invalidate every config already saved in NVS. "" = never named;
// a robot that has never received a CFG is running the compiled default.
#define PROG_MAX 12
static char progName[PROG_MAX] = "";
// Drifter (DRIFT ON/OFF): this robot runs the experiment with its motors off —
// the passive reference beside the actuated robots. A role, not a program, so
// it lives outside ExpCfg and a CFG to every robot can't undo it.
static bool driftMode = false;
static const char* progShown() { return progName[0] ? progName : cfg.seq == 0 ? "default" : "unnamed"; }

enum ExpState { ST_IDLE, ST_ARMED, ST_RUNNING };
static ExpState expState = ST_IDLE;
static bool     armed    = false;
static uint32_t runCount = 0;
static uint32_t bootCount = 0;

// live IMU stream to the base (drop-test verification) — off by default
static bool     imuStream    = false;
static uint16_t imuStreamMs  = 20;   // ~50 Hz
static uint32_t lastImuStream = 0;

// wall clock, in milliseconds: epoch_ms = timeEpoch0Ms + millis(); 0 => unset.
// It used to be whole seconds, re-derived as epoch - millis()/1000 on every
// 5 s TIMESET, so the logged epoch moved by up to a second per resync (even
// backwards) mid-run. Now the base sends <sec>.<ms>, small resync jitter is
// ignored, and the clock is never stepped during a run (see setEpochMs).
static int64_t  timeEpoch0Ms   = 0;
static int64_t  timePendingMs  = 0;     // a correction that arrived mid-run, applied at run end
static const int64_t TIME_SLACK_MS = 20; // ignore resyncs closer than this (radio latency jitter)
static uint64_t epochMsAt(uint32_t ms) { return timeEpoch0Ms ? (uint64_t)(timeEpoch0Ms + (int64_t)ms) : 0; }
static uint32_t epochAt(uint32_t ms)   { return (uint32_t)(epochMsAt(ms) / 1000); }
static uint32_t robotNow() { return epochAt(millis()); }
// "<sec>.<mmm>" for log rows, "0" while the clock is unset
static const char* epochStr(char* b, size_t n, uint32_t ms) {
    uint64_t e = epochMsAt(ms);
    if (!e) snprintf(b, n, "0");
    else    snprintf(b, n, "%lu.%03u", (unsigned long)(e / 1000), (unsigned)(e % 1000));
    return b;
}
// "TIMESET <sec>" (older base) or "TIMESET <sec>.<ms>" -> epoch ms, 0 = bad
static uint64_t parseEpochMs(const char* s) {
    char* e; unsigned long sec = strtoul(s, &e, 10);
    if (e == s) return 0;
    uint32_t ms = 0; int d = 0;
    if (*e == '.') for (e++; d < 3 && *e >= '0' && *e <= '9'; d++, e++) ms = ms * 10 + (*e - '0');
    while (d++ < 3) ms *= 10;
    return (uint64_t)sec * 1000 + ms;
}

static void evtLog(const char* event, const char* fmt, ...);   // on-board log, defined below

// Why did we just boot? A motor that "glitches" and a board that silently
// brown-out-resets under motor load are indistinguishable from the outside —
// this is the difference, recorded once per boot in the events file.
static const char* resetReasonName() {
    switch (esp_reset_reason()) {
        case ESP_RST_POWERON:   return "poweron";
        case ESP_RST_EXT:       return "ext";
        case ESP_RST_SW:        return "sw";
        case ESP_RST_PANIC:     return "panic";
        case ESP_RST_INT_WDT:   return "int_wdt";
        case ESP_RST_TASK_WDT:  return "task_wdt";
        case ESP_RST_WDT:       return "wdt";
        case ESP_RST_DEEPSLEEP: return "deepsleep";
        case ESP_RST_BROWNOUT:  return "BROWNOUT";   // shouting on purpose
        case ESP_RST_SDIO:      return "sdio";
        default:                return "unknown";
    }
}

// The clock is a convenience, never a dependency: rows carry t_ms regardless,
// so a run logged before the base ever showed up is still fully ordered.
static void setEpochMs(uint64_t epMs) {
    if (!epMs) return;
    int64_t off = (int64_t)epMs - (int64_t)millis();
    bool first = (timeEpoch0Ms == 0);
    if (first) {
        timeEpoch0Ms = off;
        char b[24]; evtLog("TIME", "epoch=%s", epochStr(b, sizeof(b), millis()));
        return;
    }
    int64_t d = off - timeEpoch0Ms;
    if (d > -TIME_SLACK_MS && d < TIME_SLACK_MS) { timePendingMs = 0; return; }   // jitter, not drift
    // A run file's epoch column must never jump: hold the correction until it ends.
    if (expState == ST_RUNNING) { timePendingMs = off; return; }
    timeEpoch0Ms = off; timePendingMs = 0;
    if (d > 1000 || d < -1000) evtLog("TIME", "step_ms=%ld", (long)d);   // laptop clock changed
}
static void applyPendingTime() {   // at run end
    if (timePendingMs) { timeEpoch0Ms = timePendingMs; timePendingMs = 0; }
}

static const char* stateName() {
    return expState == ST_RUNNING ? "RUNNING" : expState == ST_ARMED ? "ARMED" : "IDLE";
}

static void cfgSave() {
    prefs.begin("expcfg", false);
    prefs.putBytes("cfg", &cfg, sizeof(cfg));
    prefs.putString("pname", progName);
    prefs.putUChar("rlo", rndLo);
    prefs.putUChar("rhi", rndHi);
    prefs.putUChar("rtlo", rndTLo);
    prefs.putUChar("rthi", rndTHi);
    prefs.putBool("drift", driftMode);
    prefs.end();
}
// A robot always powers up ARMED, whatever it was before the power-cycle. The
// dashboard is a convenience: if it (or the base, or the laptop) dies
// mid-flight, switching a robot off and on again must leave it ready to fire on
// the next drop with its saved config — not sitting disarmed waiting for an
// ARM that can no longer be sent. DISARM therefore lasts only until power-off.
static void cfgLoad() {
    prefs.begin("expcfg", false);
    if (prefs.getBytesLength("cfg") == sizeof(cfg)) prefs.getBytes("cfg", &cfg, sizeof(cfg));
    String pn = prefs.getString("pname", "");
    rndLo = prefs.getUChar("rlo", rndLo);
    rndHi = prefs.getUChar("rhi", rndHi);
    rndTLo = prefs.getUChar("rtlo", rndTLo);
    rndTHi = prefs.getUChar("rthi", rndTHi);
    driftMode = prefs.getBool("drift", false);
    prefs.end();
    strncpy(progName, pn.c_str(), sizeof(progName) - 1);
    progName[sizeof(progName) - 1] = 0;
    armed    = true;
    expState = ST_ARMED;
}

// One motor field of a step: an integer speed, "R" = random (STEP_RND), or
// "-R" = random, reversed (STEP_RNDN).
static bool parseMotorField(const char*& p, int16_t& out) {
    if (*p == 'R' || *p == 'r') { out = STEP_RND; p++; return true; }
    if (*p == '-' && (p[1] == 'R' || p[1] == 'r')) { out = STEP_RNDN; p += 2; return true; }
    char* end;
    long v = strtol(p, &end, 10);
    if (end == p) return false;
    out = (int16_t)constrain(v, -255, 255);
    p = end;
    return true;
}

// "seq=5 enter=2.5 exit=4.0 nin=10 nout=10 maxms=6000 gapms=3000 rnd=100:200 steps=R:R:0:2000,0:0:R:900"
// (an optional trailing "arm=0" outside this function, handled by the CFG command itself,
// stores the config without arming — see the CFG handler below)
static bool parseCfg(const char* a, char* err, uint16_t errCap) {
    ExpCfg c = cfg;   // keep unspecified fields at their current value
    const char* p;
    if ((p = strstr(a, "seq=")))   c.seq   = strtoul(p + 4, nullptr, 10);
    if ((p = strstr(a, "enter="))) c.enter = atof(p + 6);
    if ((p = strstr(a, "exit=")))  c.exit  = atof(p + 5);
    if ((p = strstr(a, "nin=")))   c.nin   = atoi(p + 4);
    if ((p = strstr(a, "nout=")))  c.nout  = atoi(p + 5);
    if ((p = strstr(a, "maxms="))) c.maxms = strtoul(p + 6, nullptr, 10);
    if ((p = strstr(a, "gapms="))) c.gapms = strtoul(p + 6, nullptr, 10);
    if ((p = strstr(a, "reps=")))  c.reps  = (uint16_t)strtoul(p + 5, nullptr, 10);
    if ((p = strstr(a, "rearm="))) c.rearm = strtoul(p + 6, nullptr, 10) ? 1 : 0;
    if ((p = strstr(a, "steps="))) {
        p += 6;
        uint8_t n = 0;
        while (*p && n < MAX_STEPS) {
            Step s; const char* q = p; char* end;    // step = m1:m2:m3:ms, each m may be R
            if (parseMotorField(q, s.m1) && *q++ == ':' &&
                parseMotorField(q, s.m2) && *q++ == ':' &&
                parseMotorField(q, s.m3) && *q++ == ':') {
                long ms = strtol(q, &end, 10);
                if (end != q) {
                    s.ms = (uint16_t)constrain(ms, 1, 20000);
                    c.steps[n++] = s;
                }
            }
            const char* comma = strchr(p, ',');
            if (!comma) break;
            p = comma + 1;
        }
        c.nSteps = n;
    }
    if (c.exit < c.enter)   { snprintf(err, errCap, "exit<enter"); return false; }   // == is normal now (dashboard sends one shared threshold)
    if (c.nSteps < 1)       { snprintf(err, errCap, "no steps");    return false; }
    if (c.nin  < 1) c.nin  = 1;
    if (c.nout < 1) c.nout = 1;
    if (c.maxms < 100) c.maxms = 100;
    // rnd=lo:hi (flywheels) / rndt=lo:hi (thruster) — bounds for R steps,
    // 0..255; given the wrong way round, swapped. Parsed fully before either
    // is applied, so a bad one leaves both ranges as they were.
    int fLo = rndLo, fHi = rndHi, tLo = rndTLo, tHi = rndTHi;
    if ((p = strstr(a, "rnd=")) && sscanf(p + 4, "%d:%d", &fLo, &fHi) != 2)
        { snprintf(err, errCap, "bad rnd");  return false; }
    if ((p = strstr(a, "rndt=")) && sscanf(p + 5, "%d:%d", &tLo, &tHi) != 2)
        { snprintf(err, errCap, "bad rndt"); return false; }
    fLo = constrain(fLo, 0, 255); fHi = constrain(fHi, 0, 255);
    tLo = constrain(tLo, 0, 255); tHi = constrain(tHi, 0, 255);
    rndLo  = (uint8_t)min(fLo, fHi); rndHi  = (uint8_t)max(fLo, fHi);
    rndTLo = (uint8_t)min(tLo, tHi); rndTHi = (uint8_t)max(tLo, tHi);
    cfg = c;
    // name=<preset>: one token, [A-Za-z0-9_-]. Absent = keep the current name.
    if ((p = strstr(a, "name="))) {
        p += 5;
        uint8_t n = 0;
        while (*p && n < PROG_MAX - 1 && (isalnum((unsigned char)*p) || *p == '_' || *p == '-'))
            progName[n++] = *p++;
        progName[n] = 0;
    }
    return true;
}

// find `tok` in `s` only at a word boundary (start of string or after whitespace) —
// e.g. "arm=" must not match inside "rearm=".
static bool hasToken(const char* s, const char* tok) {
    size_t tlen = strlen(tok);
    for (const char* p = strstr(s, tok); p; p = strstr(p + tlen, tok))
        if (p == s || isspace((unsigned char)p[-1])) return true;
    return false;
}

// "Will fire on the very next drop." Defined with the state machine below, but
// the LEDs need it too — and both must use this one predicate, because an
// indicator that disagrees with the trigger is worse than no indicator.
static bool     expReady();
static uint32_t lockoutLeftMs();

// Global strip brightness. FastLED scales every colour by this, so it also sets
// how far apart the status hues actually look: at a very low setting the
// magenta/yellow distinction on LED 3 collapses. Floor of 1 rather than 0,
// because a powered robot must always show *something* — that is the whole
// point of the alive LED.
static void setLedBright(uint8_t b, bool persist) {
    ledBright = b < 1 ? 1 : b;
    FastLED.setBrightness(ledBright);
    FastLED.show();          // brightness is not a colour change, so updateLeds() won't push it
    if (persist) {
        ledBrightSaved = ledBright;
        prefs.begin("led", false);
        prefs.putUChar("bright", ledBrightSaved);
        prefs.end();
    }
}

// Every status colour at once, then back to whatever was showing. Used by
// LED SHOW to judge a brightness setting before committing to it.
static void ledPalettePreview(uint16_t ms) {
    CRGB saved[NUM_LEDS];
    memcpy(saved, leds, sizeof(saved));
    fill_solid(leds, NUM_LEDS, CRGB::Black);
    leds[LED_ALIVE] = CRGB(55, 55, 55);   // alive
    leds[LED_IMU]   = CRGB( 0, 80,  0);   // ok
    leds[LED_SD]    = CRGB(90,  0,  0);   // fail
    leds[LED_ARMED] = CRGB(80, 80,  0);   // ready — the one that matters most
    leds[2]         = CRGB(70,  0, 45);   // lockout
    leds[1]         = CRGB(110, 30, 0);   // running
    leds[0]         = CRGB( 0,  0, 255);  // motor driven
    FastLED.show();
    delay(ms);
    memcpy(leds, saved, sizeof(saved));
    FastLED.show();
}

// ---- LEDs: alive / IMU / SD status + motor-running (see layout above) ----
// FastLED.show() bit-bangs the strip with interrupts off, which perturbs
// ESP-NOW timing — so only push when a colour actually changes.
//
// A config just received (CFG) blinks LED 3 for CFG_BLINK_MS, so "did this
// robot get the new program?" is answered by looking at it. It blinks in the
// colour it then settles on (yellow when the send also armed it), or white if
// that colour is off (config stored with arm=0 on a disarmed robot).
static const uint32_t CFG_BLINK_MS   = 1500;
static const uint32_t CFG_BLINK_HALF = 150;   // 5 on/off flashes
static bool     cfgBlinking   = false;
static uint32_t cfgBlinkStart = 0;
static void updateLeds() {
    const CRGB ok = CRGB(0, 80, 0), bad = CRGB(90, 0, 0), run = CRGB(0, 0, 255);

    CRGB want[NUM_LEDS] = {};
    // White, not yellow: yellow belongs to LED 3 alone, so a yellow light on the
    // strip always means "drop it now and it fires" and nothing else.
    want[LED_ALIVE] = CRGB(55, 55, 55);          // firmware alive — always on
    want[LED_IMU]   = imuOk ? ok : bad;
    want[LED_SD]    = sdOk  ? ok : bad;
    // LED 3 answers one question at a glance: what happens to the next drop?
    //   yellow  = ready — drop it now and it fires
    //   orange  = running a sequence right now
    //   magenta = armed, but inside the gapms lockout — a drop is ignored
    //   off     = disarmed
    // The three hues are kept far apart from each other and clear of the SD LED
    // next door (green/red) and the motor LEDs (pure blue). Running used to be
    // cyan, which read as blue next to the motor LEDs — orange has no
    // neighbour it can be mistaken for while the motors are lit.
    want[LED_ARMED] = expReady()             ? CRGB(80, 80,  0)
                    : expState == ST_RUNNING ? CRGB(110, 30, 0)
                    : armed                  ? CRGB(70,  0, 45)
                                             : CRGB::Black;
    if (cfgBlinking) {
        uint32_t t = millis() - cfgBlinkStart;
        if (t >= CFG_BLINK_MS)                 cfgBlinking = false;
        else if ((t / CFG_BLINK_HALF) & 1)     want[LED_ARMED] = CRGB::Black;
        else if (!want[LED_ARMED])             want[LED_ARMED] = CRGB(55, 55, 55);
    }
    want[0] = motorOn[0] ? run : CRGB::Black;    // M1
    want[1] = motorOn[1] ? run : CRGB::Black;    // M2
    want[2] = motorOn[2] ? run : CRGB::Black;    // M3

    bool changed = false;
    for (int i = 0; i < NUM_LEDS; i++)
        if (leds[i] != want[i]) { leds[i] = want[i]; changed = true; }
    if (changed) FastLED.show();
}

// ═══ safety gate (safety-filtering branch) ═══════════════════════════════
// SAFE ON hands the motors a veto from the laptop safety filter: the base
// relays the filter's 10 Hz decisions as broadcast "SGATE <seq> <maskhex>"
// frames, where bit (id-1) of the mask means "thrust allowed for robot id".
// While the gate is CLOSED — vetoed, or no fresh SGATE within
// SAFE_TIMEOUT_MS (deadman: dead laptop, dead base or lost link = coast) —
// every motor output is forced to zero. The run state machine keeps walking
// its step list, so a gate that reopens resumes the experiment at the step
// it is on now, not the one it was vetoed at.
//
// RAM only: a power-cycle boots SAFE OFF, so a robot can never be stranded
// coasting by a gate nobody is feeding (same reasoning as benchMode).
static bool     safeMode     = false;   // SAFE ON/OFF
static bool     safeAllowed  = false;   // latest SGATE verdict for this robot
static uint32_t safeLastMs   = 0;       // millis() when that verdict arrived
static uint32_t safeSeq      = 0;       // sequence of the last applied SGATE
static uint32_t safeGates    = 0;       // SGATE frames heard (diagnostics)
static uint32_t safeVetoes   = 0;       // open -> closed edges
static const uint32_t SAFE_TIMEOUT_MS = 600;   // 6 missed control periods

// One predicate, used by the motor writes, the LEDs and SAFE? alike —
// an indicator that disagrees with the veto would be worse than none.
static bool safeGateOk() {
    return !safeMode || (safeAllowed && millis() - safeLastMs < SAFE_TIMEOUT_MS);
}

// commanded maneuver (TURN / BURN / EVADE), defined after the state machine
static bool mnvActive = false;
static void mnvAbort(const char* why);

// ---- motors --------------------------------------------------------
static void motorInit() {
    ledcSetup(CH_M1A, PWM_FREQ, PWM_RES); ledcAttachPin(M1_IN1, CH_M1A);
    ledcSetup(CH_M1B, PWM_FREQ, PWM_RES); ledcAttachPin(M1_IN2, CH_M1B);
    ledcSetup(CH_M2A, PWM_FREQ, PWM_RES); ledcAttachPin(M2_IN1, CH_M2A);
    ledcSetup(CH_M2B, PWM_FREQ, PWM_RES); ledcAttachPin(M2_IN2, CH_M2B);
    ledcSetup(CH_M3A, PWM_FREQ, PWM_RES); ledcAttachPin(M3_IN1, CH_M3A);
    ledcSetup(CH_M3B, PWM_FREQ, PWM_RES); ledcAttachPin(M3_IN2, CH_M3B);
}
static void setMotor(uint8_t n, int speed) {
    int a, b;
    switch (n) {
        case 1: a = CH_M1A; b = CH_M1B; break;
        case 2: a = CH_M2A; b = CH_M2B; break;
        case 3: a = CH_M3A; b = CH_M3B; break;
        default: return;
    }
    speed = constrain(speed, -255, 255);
    // Safety-gate backstop: EVERY motor write funnels through here (step lists,
    // manual M commands, pulses), so a closed gate turns each one into coast.
    // M<n> PULSE blocks in delay() after its write, so a veto arriving
    // mid-pulse takes effect only at the pulse's end (<= 2 s) — pulses are a
    // bench-test verb, never part of a gated flight run.
    if (speed != 0 && !safeGateOk()) speed = 0;
    if      (speed > 0) { ledcWrite(a, speed);  ledcWrite(b, 0);      }
    else if (speed < 0) { ledcWrite(a, 0);      ledcWrite(b, -speed); }
    else                { ledcWrite(a, 0);      ledcWrite(b, 0);      }   // coast
    motorOn[n - 1]  = (speed != 0);
    motorCmd[n - 1] = (int16_t)speed;
    updateLeds();
}
static void allMotorsOff() { setMotor(1, 0); setMotor(2, 0); setMotor(3, 0); }

// The autonomy state machine and the operator must never both own the motors.
// A RUN re-drives all three from applyStep() at every step boundary, so a hand
// command is silently overwritten a fraction of a second later — which is
// indistinguishable from a glitching motor. Worse, while ARMED the vibration of
// a manually driven motor can itself satisfy the trigger, starting a run that
// then fights the very command that caused it.
//
// `M<n> PULSE` is exempt from the ARMED check on purpose: it blocks inside
// delay(), so loop() and expTick() cannot run while it executes. It is atomic
// and clears itself, which is why the fleet peripheral test never glitches.
static bool motorsBusy(const char* verb, char* reply, uint16_t cap, bool alsoArmed) {
    if (mnvActive)              { snprintf(reply, cap, "%s ERR maneuver", verb); return true; }
    if (expState == ST_RUNNING) { snprintf(reply, cap, "%s ERR running", verb); return true; }
    if (alsoArmed && armed)     { snprintf(reply, cap, "%s ERR armed", verb);   return true; }
    return false;
}

// ═══ on-board logging (SD) ═════════════════════════════════════════════
// Everything the robot records goes to its own card first. Nothing below needs
// the base, the dashboard or a valid clock, so a comms dropout or a base reboot
// costs only the `epoch` column, and a robot power-cycle costs at most the
// samples buffered since the last flush (LOG_FLUSH_MS).
//
// Per session folder — `SESSION <name>`, default "test", kept in NVS so it
// survives a power-cycle and only has to be set once for the whole experiment:
//   /<sess>/z<id>_b<boot>_events.csv   one row per state change, flushed on write
//   /<sess>/z<id>_b<boot>_r<nn>.csv    one per run, 100 Hz samples
//   /<sess>/manifest.csv               one row per file opened
//
// The NVS boot counter is in every filename, so nothing can collide with a file
// from an earlier power-on even when the clock is never set. PRE_SAMPLES of IMU
// history is always kept in RAM and written into each run file at RUN_START:
// that's what makes opening the file at trigger time harmless, since the motors
// start first and the samples covering the open are already captured.
#define SESS_MAX       20
#define LOG_PATH_MAX   64
#define RUN_BUF_SZ   1536
#define RD_CHUNK      165   // -> 220 base64 chars; "D <off> <n> " keeps it inside a 238-byte frame

static const uint16_t PRE_SAMPLES  = 200;    // 2 s at 100 Hz of pre-trigger context
static const uint32_t LOG_FLUSH_MS = 1000;   // an unexpected power cut costs at most this
static const uint32_t SD_RETRY_MS  = 5000;   // remount attempt after a card error

static char     sessName[SESS_MAX] = "test";
static bool     logEnabled = true;
static File     evtFile, runFile;
static bool     evtOpen = false, runOpen = false;
static char     evtPath[LOG_PATH_MAX] = "";
static char     runPath[LOG_PATH_MAX] = "";
static uint16_t runIdx  = 0;                 // r01, r02 … within this boot
static uint32_t runRows = 0, sdErrs = 0;
static uint32_t lastFlushMs = 0, lastMountMs = 0, lastRunLogMs = 0;
static uint16_t runLogMs = 10;               // 100 Hz while RUNNING
static char     runBuf[RUN_BUF_SZ];
static uint16_t runBufLen = 0;
static bool     logBulk = false;    // inside preDump(): skip the per-buffer fsync

// rolling pre-trigger history — always filling, dumped into each run file
struct PreSample { uint32_t t; float ax, ay, az, gx, gy, gz, g; };
static PreSample preBuf[PRE_SAMPLES];
static uint16_t  preCount = 0, preHead = 0;

// A card that browns out or shakes loose must not take the experiment with it:
// the state machine and the motors carry on, the SD LED goes red, and logging
// rejoins if the card comes back.
static void sdFail(const char* why) {
    sdErrs++;
    sdOk = false;
    if (evtOpen) { evtFile.close(); evtOpen = false; }
    if (runOpen) { runFile.close(); runOpen = false; }
    runBufLen = 0;
    Serial.printf("SD_ERR %s\n", why);
    updateLeds();
}

// The session name becomes a path element — keep it to characters that both FAT
// and our own space-separated protocol are happy with.
static void sessSanitize(char* s) {
    char* w = s;
    for (const char* r = s; *r; r++)
        if (isalnum((unsigned char)*r) || *r == '_' || *r == '-') *w++ = *r;
    *w = 0;
    if (!s[0]) strcpy(s, "test");
}

static void sessLoad() {
    prefs.begin("sess", false);
    String s = prefs.getString("name", "test");
    prefs.end();
    strncpy(sessName, s.c_str(), sizeof(sessName) - 1);
    sessName[sizeof(sessName) - 1] = 0;
    sessSanitize(sessName);
}
static void sessSave() {
    prefs.begin("sess", false);
    prefs.putString("name", sessName);
    prefs.end();
}

static bool sessDir(char* out, uint16_t cap) {
    snprintf(out, cap, "/%s", sessName);
    if (!SD.exists(out) && !SD.mkdir(out)) { sdFail("mkdir"); return false; }
    return true;
}

// An index of the card, so a folder full of runs is readable without opening
// every file. Appended and closed immediately — never held open.
static void manifestAdd(const char* path, const char* kind) {
    if (!sdOk) return;
    char p[LOG_PATH_MAX];
    snprintf(p, sizeof(p), "/%s/manifest.csv", sessName);
    bool fresh = !SD.exists(p);
    File m = SD.open(p, FILE_APPEND);
    if (!m) return;
    if (fresh) m.print("epoch,t_ms,robot,boot,kind,file,cfg_seq\n");
    char eb[24]; uint32_t nowMs = millis();
    m.printf("%s,%lu,%u,%lu,%s,%s,%lu\n",
             epochStr(eb, sizeof(eb), nowMs), (unsigned long)nowMs, myId,
             (unsigned long)bootCount, kind, path, (unsigned long)cfg.seq);
    m.close();
}

// ---- events: what happened, flushed on every write --------------------
static void evtOpenFile() {
    if (!sdOk || !logEnabled || evtOpen) return;
    char dir[LOG_PATH_MAX];
    if (!sessDir(dir, sizeof(dir))) return;
    snprintf(evtPath, sizeof(evtPath), "%s/z%u_b%03lu_events.csv",
             dir, myId, (unsigned long)bootCount);
    bool fresh = !SD.exists(evtPath);
    evtFile = SD.open(evtPath, FILE_APPEND);   // append: a remount continues the same file
    if (!evtFile) { sdFail("evt open"); return; }
    evtOpen = true;
    if (fresh) {
        evtFile.printf("# robot=%u %s boot=%lu session=%s\n",
                       myId, nameFromId(myId), (unsigned long)bootCount, sessName);
        evtFile.print("epoch,t_ms,event,detail\n");
        manifestAdd(evtPath, "events");
    }
    evtFile.flush();
}

// The whole config on one line. `seq` alone is a pointer into the dashboard's
// state, not data — if the dashboard is reinstalled, or the config came back
// from NVS after a power-cycle, nothing on the card says what it actually was.
// Every log therefore carries the settings themselves, and stays readable on
// its own years later.
static const char* motorStr(int16_t v, char* b) {   // "R"/"-R" for random, else the speed
    if (v == STEP_RND)  return "R";
    if (v == STEP_RNDN) return "-R";
    snprintf(b, 6, "%d", v);
    return b;
}
static uint16_t cfgDescribe(char* out, uint16_t cap) {
    int n = snprintf(out, cap,
                     "seq=%lu name=%s enter=%.2f exit=%.2f nin=%u nout=%u maxms=%lu "
                     "gapms=%lu reps=%u rearm=%u rnd=%u:%u rndt=%u:%u steps=",
                     (unsigned long)cfg.seq, progShown(), cfg.enter, cfg.exit,
                     cfg.nin, cfg.nout, (unsigned long)cfg.maxms,
                     (unsigned long)cfg.gapms, cfg.reps, cfg.rearm,
                     rndLo, rndHi, rndTLo, rndTHi);
    if (n < 0) return 0;
    for (uint8_t i = 0; i < cfg.nSteps && n < (int)cap - 1; i++) {
        char b1[6], b2[6], b3[6];
        int k = snprintf(out + n, cap - n, "%s%s:%s:%s:%u", i ? "," : "",
                         motorStr(cfg.steps[i].m1, b1), motorStr(cfg.steps[i].m2, b2),
                         motorStr(cfg.steps[i].m3, b3), cfg.steps[i].ms);
        if (k < 0) break;
        n += k;
    }
    return (uint16_t)(n < (int)cap ? n : cap - 1);
}

static void evtLog(const char* event, const char* fmt, ...) {
    char detail[320];        // holds a full cfgDescribe() — this file is local,
                             // so it is not bound by the 238-byte radio frame
    detail[0] = 0;
    if (fmt) {
        va_list ap; va_start(ap, fmt);
        vsnprintf(detail, sizeof(detail), fmt, ap);
        va_end(ap);
    }
    Serial.printf("EV %s %s\n", event, detail);
    if (!logEnabled) return;
    if (!evtOpen) evtOpenFile();
    if (!evtOpen) return;
    char eb[24]; uint32_t nowMs = millis();
    if (evtFile.printf("%s,%lu,%s,%s\n", epochStr(eb, sizeof(eb), nowMs),
                       (unsigned long)nowMs, event, detail) <= 0) {
        sdFail("evt write");
        return;
    }
    evtFile.flush();      // events are small and rare — pay for durability here
}

// ---- run samples: buffered, flushed on a cadence -----------------------
static void runFlush() {
    if (!runOpen || !runBufLen) return;
    size_t want = runBufLen;
    runBufLen = 0;
    lastFlushMs = millis();
    if (runFile.write((const uint8_t*)runBuf, want) != want) { sdFail("run write"); return; }
    if (!logBulk) runFile.flush();   // the fsync is the slow half — skip it mid-dump
}

static void runPut(const char* s) {
    uint16_t n = (uint16_t)strlen(s);
    if (!runOpen || n >= RUN_BUF_SZ) return;
    if (runBufLen + n >= RUN_BUF_SZ) runFlush();
    if (!runOpen) return;                        // the flush may have failed the card
    memcpy(runBuf + runBufLen, s, n);
    runBufLen += n;
}

static void runRow(uint32_t t, const char* phase,
                   float ax, float ay, float az, float gx, float gy, float gz, float g,
                   int m1, int m2, int m3, const char* event) {
    char row[184], eb[24];
    snprintf(row, sizeof(row),
             "%lu,%s,%s,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%s\n",
             (unsigned long)t, epochStr(eb, sizeof(eb), t), phase,
             ax, ay, az, gx, gy, gz, g, m1, m2, m3, event ? event : "");
    runPut(row);
    runRows++;
}

static void prePush(uint32_t t, float ax, float ay, float az,
                    float gx, float gy, float gz, float g) {
    PreSample& s = preBuf[preHead];
    s.t = t; s.ax = ax; s.ay = ay; s.az = az; s.gx = gx; s.gy = gy; s.gz = gz; s.g = g;
    preHead = (uint16_t)((preHead + 1) % PRE_SAMPLES);
    if (preCount < PRE_SAMPLES) preCount++;
}

// Mark a moment in the run file using the most recent sample, so the CSV is
// self-contained and you can find RUN_START/RUN_END without the events file.
static void runEventRow(const char* event) {
    if (!runOpen || !preCount) return;
    const PreSample& s = preBuf[(preHead + PRE_SAMPLES - 1) % PRE_SAMPLES];
    runRow(millis(), stateName(), s.ax, s.ay, s.az, s.gx, s.gy, s.gz, s.g,
           motorCmd[0], motorCmd[1], motorCmd[2], event);
}

// The RAM history, oldest first. Called once the motors are already turning, so
// the ~50 ms it costs delays only the first logged sample of the run, never the
// step itself — and it is one bulk write, not one fsync per buffer.
static void preDump() {
    uint16_t n = preCount;
    uint16_t i0 = (uint16_t)((preHead + PRE_SAMPLES - n) % PRE_SAMPLES);
    logBulk = true;
    for (uint16_t i = 0; i < n; i++) {
        const PreSample& s = preBuf[(i0 + i) % PRE_SAMPLES];
        runRow(s.t, "PRE", s.ax, s.ay, s.az, s.gx, s.gy, s.gz, s.g, 0, 0, 0, "");
    }
    logBulk = false;
    runFlush();
}

static void runOpenFile() {
    if (!sdOk || !logEnabled || runOpen) return;
    char dir[LOG_PATH_MAX];
    if (!sessDir(dir, sizeof(dir))) return;
    for (uint8_t tries = 0; tries < 100; tries++) {
        runIdx++;
        snprintf(runPath, sizeof(runPath), "%s/z%u_b%03lu_r%02u.csv",
                 dir, myId, (unsigned long)bootCount, runIdx);
        if (!SD.exists(runPath)) break;          // never truncate an existing run
    }
    runFile = SD.open(runPath, FILE_WRITE);
    if (!runFile) { sdFail("run open"); return; }
    runOpen = true; runRows = 0; runBufLen = 0; lastFlushMs = millis();
    {   // full config in the header, so a run file explains itself on its own
        char d[320]; cfgDescribe(d, sizeof(d));
        runFile.printf("# robot=%u %s boot=%lu run=%u session=%s opened_epoch=%lu drift=%d %s\n",
                       myId, nameFromId(myId), (unsigned long)bootCount, runIdx,
                       sessName, (unsigned long)robotNow(), driftMode ? 1 : 0, d);
    }
    runFile.print("t_ms,epoch,phase,ax,ay,az,gx,gy,gz,g,m1,m2,m3,event\n");
    runFile.flush();
    manifestAdd(runPath, "run");
}

static void runCloseFile() {
    if (!runOpen) return;
    runFlush();
    if (runOpen) { runFile.close(); runOpen = false; }
}

static void sdRetry() {
    if (sdOk || millis() - lastMountMs < SD_RETRY_MS) return;
    lastMountMs = millis();
    SD.end();
    if (!SD.begin(SD_CS)) return;
    sdOk = true;
    updateLeds();
    evtOpenFile();
    evtLog("SD_REMOUNT", "errs=%lu", (unsigned long)sdErrs);
}

// ---- base64 for file download over the text channel -------------------
static const char B64C[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static uint16_t b64enc(const uint8_t* in, uint16_t n, char* out) {
    uint16_t o = 0;
    for (uint16_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < n) v |= (uint32_t)in[i + 1] << 8;
        if (i + 2 < n) v |= in[i + 2];
        out[o++] = B64C[(v >> 18) & 63];
        out[o++] = B64C[(v >> 12) & 63];
        out[o++] = (i + 1 < n) ? B64C[(v >> 6) & 63] : '=';
        out[o++] = (i + 2 < n) ? B64C[v & 63]        : '=';
    }
    out[o] = 0;
    return o;
}

// CRC-32 (IEEE, byte-for-byte the same as Python's zlib.crc32) so the laptop
// can prove a downloaded copy matches the card instead of hoping it does.
static uint32_t crc32Update(uint32_t crc, const uint8_t* p, uint16_t n) {
    crc = ~crc;
    while (n--) {
        crc ^= *p++;
        for (uint8_t k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1)));
    }
    return ~crc;
}

// ---- transfer safety ---------------------------------------------------
// FAT has no file locking. Opening a second handle on a file the robot still
// holds open for writing races that handle's cached directory and FAT state,
// and that is exactly how a card gets corrupted — so it is never allowed:
//   * while a run is in progress nothing is served at all (the card belongs to
//     the run; logging must never contend with a download)
//   * the open run file is refused until the run ends
//   * the events file, held open for the whole boot, is CLOSED before it is
//     read and reopened in append mode by the next event — no data is lost,
//     because events are flushed as they are written
// Reads never modify the card, so an abandoned, repeated or interrupted
// transfer cannot damage or lose anything.
static bool xferDeny(const char* verb, const char* path, char* reply, uint16_t cap) {
    if (!sdOk)                  { snprintf(reply, cap, "%s ERR nosd", verb);    return true; }
    if (expState == ST_RUNNING) { snprintf(reply, cap, "%s ERR running", verb); return true; }
    if (path && runOpen && strcmp(path, runPath) == 0) {
        snprintf(reply, cap, "%s ERR busy", verb);
        return true;
    }
    if (path && evtOpen && strcmp(path, evtPath) == 0) {
        evtFile.close();
        evtOpen = false;        // evtLog() reopens it (append) on the next event
    }
    return false;
}

// ═══ autonomy state machine — IDLE / ARMED / RUNNING ═══════════════════
// Fed |a| in g at ~100 Hz from loop(). ARMED -> RUNNING when |a| stays below
// cfg.enter for cfg.nin samples (and the gapms lockout has elapsed). RUNNING
// walks cfg.steps (each sets all 3 motors for its ms), looping if reps==0,
// and ends on: sequence complete, |a| back above cfg.exit for cfg.nout
// samples, cfg.maxms elapsed, or a STOP. One run per arm — ends disarmed
// (unless rearm=1). Power-up always starts ARMED; see cfgLoad().
static const char* const RUN_REASON[] = { "done", "exit", "timeout", "stop", "abort" };
enum { RR_DONE, RR_EXIT, RR_TIMEOUT, RR_STOP, RR_ABORT };

static uint32_t runStartMs = 0, stepStartMs = 0, lastRunEndMs = 0;
// gapms is a lockout measured from the END OF THE LAST RUN, so it must not
// apply before there has been one: without this flag `lastRunEndMs == 0` makes
// `millis() - lastRunEndMs` tiny right after boot and a freshly armed robot
// silently ignores every drop for the first gapms of its life.
//
// It is also cleared by an explicit operator ARM. gapms exists to stop one
// parabola's recovery bump from re-triggering a second run — an automatic
// hazard. It was never meant to override someone deliberately pressing Arm,
// and doing so produces the worst possible state: armed, looks armed, ignores
// you, and pressing Arm again changes nothing.
static bool     lockoutActive = false;
static bool     blockedLogged = false;   // one TRIG_BLOCKED per lockout window
static uint8_t  stepIdx = 0;
static uint16_t repDone = 0;
static uint16_t loopIdx = 0;          // passes through the step list this run (0 = first)
static uint16_t belowCount = 0, aboveCount = 0;
static bool     ignoreExit = false;   // manual bench run: skip the |a|>exit end condition, end on maxms only
// Bench mode (BENCH ON/OFF): every run, however it starts — GO, or a drop —
// ignores the g-exit and ends only at maxms / STOP / ABORT, because on a bench
// the robot sits at 1 g and would otherwise end each run instantly. RAM only:
// every power-up starts with it OFF, so a robot can't fly with it left on.
static bool     benchMode  = false;

// ms until the re-trigger lockout expires; 0 = not waiting on it
static uint32_t lockoutLeftMs() {
    if (!lockoutActive) return 0;
    uint32_t since = millis() - lastRunEndMs;
    return since >= cfg.gapms ? 0 : cfg.gapms - since;
}

// The single source of truth for "a drop right now starts a run": used by the
// trigger, the ARMED LED and CFGSTAT, so none of them can lie about the others.
static bool expReady() {
    return armed && expState == ST_ARMED && lockoutLeftMs() == 0;
}

// One status line, used both as the CFGSTAT reply and as the unprompted
// announcement at boot — so the dashboard parses exactly one format.
// ready/wait: armed is not the same as able to trigger — see expReady()
static void cfgStatLine(char* out, uint16_t cap) {
    snprintf(out, cap,
             "CFGSTAT seq=%lu armed=%d ready=%d wait=%lu state=%s runs=%lu "
             "steps=%u reps=%u rearm=%u enter=%.2f exit=%.2f t=%lu prog=%s bench=%d drift=%d boot=%lu file=%u safe=%d",
             (unsigned long)cfg.seq, armed ? 1 : 0, expReady() ? 1 : 0,
             (unsigned long)lockoutLeftMs(), stateName(),
             (unsigned long)runCount, cfg.nSteps, cfg.reps, cfg.rearm,
             cfg.enter, cfg.exit, (unsigned long)robotNow(), progShown(), benchMode ? 1 : 0, driftMode ? 1 : 0,
             (unsigned long)bootCount, runIdx,    // file = last run file's rNN this boot, 0 = none yet
             safeMode ? (safeGateOk() ? 1 : 2) : 0);   // safe: 0 off, 1 on+open, 2 on+vetoed
}

static bool cfgHasRnd() {
    for (uint8_t i = 0; i < cfg.nSteps; i++)
        if (isRnd(cfg.steps[i].m1) || isRnd(cfg.steps[i].m2) || isRnd(cfg.steps[i].m3))
            return true;
    return false;
}
// New random speeds for M1..M3, one draw per pass through the step list.
static void rndDraw() {
    for (int i = 0; i < 3; i++) {
        uint8_t lo = i < 2 ? rndLo : rndTLo, hi = i < 2 ? rndHi : rndTHi;   // M3 = thruster range
        rndNow[i] = (int16_t)(lo + esp_random() % (uint32_t)(hi - lo + 1));
    }
}
// Called after the motors are already set, so the event-file flush never
// delays a step. The sample rows carry the speeds too; this is the summary.
static void rndLog() {
    if (cfgHasRnd() && !driftMode)
        evtLog("RND", "loop=%u m1=%d m2=%d m3=%d", loopIdx, rndNow[0], rndNow[1], rndNow[2]);
}

static void applyStep() {
    if (driftMode) { allMotorsOff(); return; }   // still walks the steps, drives nothing
    if (!safeGateOk()) { allMotorsOff(); return; }   // gate closed: steps advance, motors coast
    if (mnvActive) return;       // a commanded maneuver owns the motors; mnvEnd() re-drives the step
    const Step& s = cfg.steps[stepIdx];
    auto v = [](int16_t m, int i) {
        return m == STEP_RND ? rndNow[i] : m == STEP_RNDN ? (int16_t)-rndNow[i] : m;
    };
    setMotor(1, v(s.m1, 0)); setMotor(2, v(s.m2, 1)); setMotor(3, v(s.m3, 2));
}

static void expStartRun(const char* trig, bool noExit = false) {
    runStartMs = stepStartMs = millis();
    ignoreExit = noExit || benchMode;
    stepIdx = 0; repDone = 0; loopIdx = 0; aboveCount = belowCount = 0;
    expState = ST_RUNNING;
    updateLeds();
    rndDraw();
    applyStep();                 // motors first — everything below is bookkeeping,
    lastRunLogMs = 0;            // and the samples it costs are already in preBuf
    runOpenFile();
    preDump();                   // the 2 s before the trigger, straight from RAM
    runEventRow("RUN_START");
    evtLog("RUN_START", "trig=%s seq=%lu file=%s", trig, (unsigned long)cfg.seq,
           runOpen ? runPath : "none");
    rndLog();
    char b[96];
    snprintf(b, sizeof(b), "RUN START trig=%s seq=%lu boot=%lu file=%u", trig, (unsigned long)cfg.seq,
             (unsigned long)bootCount, runIdx);
    nowlink::sendText(nowlink::NOW_BASE_ID, b, /*reliable=*/false);
    Serial.println(b);
}

static void expEndRun(int reason) {
    allMotorsOff();
    applyPendingTime();          // a clock correction held back during the run
    lastRunEndMs  = millis();
    lockoutActive   = true;     // from here on the gapms lockout genuinely applies
    blockedLogged = false;
    belowCount = aboveCount = 0;
    if (reason != RR_ABORT) runCount++;
    // stay armed unless the operator explicitly stopped it — fire on every
    // drop (done / exit / maxms all re-arm); persists a power-cycle via NVS
    bool keepArmed = cfg.rearm && reason != RR_STOP && reason != RR_ABORT;
    armed = keepArmed;
    expState = keepArmed ? ST_ARMED : ST_IDLE;
    updateLeds();
    cfgSave();
    {
        char ev[32];
        snprintf(ev, sizeof(ev), "RUN_END:%s", RUN_REASON[reason]);
        runEventRow(ev);
    }
    evtLog("RUN_END", "reason=%s ms=%lu rows=%lu runs=%lu armed=%d file=%s",
           RUN_REASON[reason], (unsigned long)(millis() - runStartMs),
           (unsigned long)runRows, (unsigned long)runCount, keepArmed ? 1 : 0,
           runOpen ? runPath : "none");
    runCloseFile();
    char b[80];
    snprintf(b, sizeof(b), "RUN END reason=%s ms=%lu runs=%lu armed=%d",
             RUN_REASON[reason], (unsigned long)(millis() - runStartMs),
             (unsigned long)runCount, keepArmed ? 1 : 0);
    nowlink::sendText(nowlink::NOW_BASE_ID, b, /*reliable=*/false);
    Serial.println(b);
}

static void expTick(float ag) {
    if (expState == ST_ARMED) {
        if (ag < cfg.enter) {
            if (++belowCount >= cfg.nin) {
                belowCount = 0;
                if (expReady()) {
                    expStartRun("imu");
                } else if (!blockedLogged) {
                    // A real drop that the lockout swallowed. Record it once per
                    // lockout window, so "it was armed and did nothing" is never
                    // a mystery after the fact.
                    blockedLogged = true;
                    evtLog("TRIG_BLOCKED", "reason=lockout left_ms=%lu gapms=%lu",
                           (unsigned long)lockoutLeftMs(), (unsigned long)cfg.gapms);
                }
            }
        } else {
            belowCount = 0;
        }
        return;
    }
    if (expState == ST_RUNNING) {
        if (millis() - stepStartMs >= cfg.steps[stepIdx].ms) {
            bool wrapped = false;
            if (++stepIdx >= cfg.nSteps) {
                stepIdx = 0;
                if (cfg.reps != 0 && ++repDone >= cfg.reps) { expEndRun(RR_DONE); return; }
                loopIdx++; wrapped = true;
                rndDraw();               // new random speeds for every pass
            }
            stepStartMs = millis();
            applyStep();
            if (wrapped) rndLog();
        }
        if (millis() - runStartMs >= cfg.maxms) { expEndRun(RR_TIMEOUT); return; }
        if (!ignoreExit && ag > cfg.exit) {
            if (++aboveCount >= cfg.nout) { expEndRun(RR_EXIT); return; }
        } else {
            aboveCount = 0;
        }
    }
}

// ═══ commanded maneuver: TURN / BURN / EVADE (safety-filtering branch) ═══
// The laptop's evade filter asks a robot to slew to a new heading with one
// flywheel and then fire the thruster. Nothing here knows world headings: the
// laptop turns its 3D command into "flywheel w, signed angle" from the robot's
// tag attitude, and the robot measures the angle it really turns by integrating
// the gyro. Non-blocking — stepped from the 100 Hz IMU sample in loop() — so
// SGATE frames, STOP and the deadman keep working while a maneuver runs.
//
//   EVADE <w> <deg> <burn_ms> [wpwm] [tpwm]   slew, stop, burn
//   TURN  <w> <deg> [wpwm]                    slew + stop only (calibration)
//   BURN  <ms> [tpwm]                         thruster only, non-blocking
//   EVADE?                                    phase, angle so far, last result
//   EVCFG [lead=<deg>] [rate=<deg/s>] [slewmax=<ms>] [stopmax=<ms>] [stop=0|2]
//
// Phases: SLEW  flywheel w at +/-wpwm until the integrated angle passes
//               |deg| - lead, or slewmax elapses
//         STOP  stop=2: flywheel reversed until the body rate falls under
//               `rate` (free space: the body keeps turning as long as the
//               wheel spins, so the wheel must be spun down); stop=0: wheel
//               cut and the rate watched (bench, friction); stopmax caps it
//         BURN  thruster at tpwm for burn_ms
// Any phase ends early on STOP/BRAKE/ABORT, a closed safety gate, or a newer
// maneuver command. The result goes to the base as one line,
//   EVADE DONE id=<id> n=<count> reason=<ok|gate|stop|slewmax|override> w= deg_cmd= deg=
//              slew_ms= stop_ms= burn_ms= ax= ay= az= rate=
// where ax/ay/az are the integrated gyro angles per IMU axis (deg): that is
// how the bench learns which body axis each flywheel turns, how fast, and
// how far it overshoots (deg vs deg_cmd) — the slew time and heading cone the
// filter assumes (safety/evade_filter.py reorient_s, cone_deg).
enum MnvPhase { MNV_NONE, MNV_SLEW, MNV_STOP, MNV_BURN };
static MnvPhase mnvPhase = MNV_NONE;
static uint8_t  mnvWheel = 1;
static int16_t  mnvWpwm = 200, mnvTpwm = 150;
static float    mnvDegCmd = 0, mnvAx = 0, mnvAy = 0, mnvAz = 0, mnvRate = 0;   // deg, deg/s
static uint32_t mnvT0 = 0, mnvPhaseT0 = 0, mnvLastImuMs = 0;
static uint32_t mnvBurnMs = 0, mnvSlewMs = 0, mnvStopMs = 0, mnvCount = 0;
static const char* mnvReason = "ok";
static char     mnvLast[200] = "none";
// configuration (RAM, EVCFG): defaults are placeholders until the bench measures them
static float    mnvLeadDeg  = 0.0f;    // stop this many degrees early (overshoot compensation)
static float    mnvStopRate = 10.0f;   // deg/s: body counts as stopped below this
static uint32_t mnvSlewMax  = 3000;    // ms
static uint32_t mnvStopMax  = 1500;    // ms
static uint8_t  mnvStopMode = 2;       // 0 coast the wheel, 2 reverse it until the body stops

static float mnvAngle() { return sqrtf(mnvAx * mnvAx + mnvAy * mnvAy + mnvAz * mnvAz); }
static const char* mnvPhaseName() {
    return mnvPhase == MNV_SLEW ? "SLEW" : mnvPhase == MNV_STOP ? "STOP" : mnvPhase == MNV_BURN ? "BURN" : "NONE";
}

static void mnvEnd(const char* reason) {
    if (!mnvActive) return;
    setMotor(mnvWheel, 0);
    setMotor(3, 0);
    uint32_t now = millis();
    if (mnvPhase == MNV_SLEW) mnvSlewMs = now - mnvPhaseT0;
    if (mnvPhase == MNV_STOP) mnvStopMs = now - mnvPhaseT0;
    uint32_t burnDone = mnvPhase == MNV_BURN ? now - mnvPhaseT0 : 0;
    snprintf(mnvLast, sizeof(mnvLast),
             "n=%lu reason=%s w=%u deg_cmd=%.1f deg=%.1f slew_ms=%lu stop_ms=%lu burn_ms=%lu "
             "ax=%.1f ay=%.1f az=%.1f rate=%.1f total_ms=%lu",
             (unsigned long)mnvCount, reason, mnvWheel, mnvDegCmd, mnvAngle(),
             (unsigned long)mnvSlewMs, (unsigned long)mnvStopMs, (unsigned long)burnDone,
             mnvAx, mnvAy, mnvAz, mnvRate, (unsigned long)(now - mnvT0));
    mnvPhase = MNV_NONE;
    mnvActive = false;
    evtLog("MNV_END", "%s", mnvLast);
    if (expState == ST_RUNNING) { runEventRow("MNV_END"); applyStep(); }   // resume the step
    char b[nowlink::NOW_PAYLOAD_MAX + 1];
    snprintf(b, sizeof(b), "EVADE DONE id=%u %s", myId, mnvLast);
    nowlink::sendText(nowlink::NOW_BASE_ID, b, /*reliable=*/false);
    Serial.println(b);
}
static void mnvAbort(const char* why) { if (mnvActive) mnvEnd(why); }

static void mnvEnterStop() {
    mnvSlewMs = millis() - mnvPhaseT0;
    mnvPhase = MNV_STOP; mnvPhaseT0 = millis();
    int16_t pwm = mnvDegCmd >= 0 ? mnvWpwm : (int16_t)-mnvWpwm;
    setMotor(mnvWheel, mnvStopMode == 2 ? (int16_t)-pwm : 0);
}
static void mnvEnterBurn() {
    mnvStopMs = millis() - mnvPhaseT0;
    setMotor(mnvWheel, 0);
    if (mnvBurnMs == 0) { mnvEnd(mnvReason); return; }
    mnvPhase = MNV_BURN; mnvPhaseT0 = millis();
    setMotor(3, mnvTpwm);
}

// EVADE / TURN / BURN entry. Returns false with the reason in reply.
static bool mnvStart(uint8_t w, float deg, uint32_t burnMs, int wpwm, int tpwm,
                     const char* verb, char* reply, uint16_t cap) {
    if (driftMode)     { snprintf(reply, cap, "%s ERR drifter", verb); return false; }
    if (!safeGateOk()) { snprintf(reply, cap, "%s ERR gated", verb);   return false; }
    if (deg != 0 && (w < 1 || w > 2)) { snprintf(reply, cap, "%s ERR wheel", verb); return false; }
    if (mnvActive) mnvEnd("override");
    mnvCount++;
    mnvWheel  = (w >= 1 && w <= 2) ? w : 1;
    mnvDegCmd = constrain(deg, -720.0f, 720.0f);
    mnvBurnMs = burnMs > 5000 ? 5000 : burnMs;
    mnvWpwm   = (int16_t)constrain(wpwm, 1, 255);
    mnvTpwm   = (int16_t)constrain(tpwm, 1, 255);
    mnvAx = mnvAy = mnvAz = mnvRate = 0;
    mnvSlewMs = mnvStopMs = 0;
    mnvReason = "ok";
    mnvT0 = mnvPhaseT0 = millis();
    mnvLastImuMs = 0;
    mnvActive = true;
    if (mnvDegCmd != 0) {
        mnvPhase = MNV_SLEW;
        setMotor(mnvWheel, mnvDegCmd > 0 ? mnvWpwm : (int16_t)-mnvWpwm);
    } else if (mnvBurnMs > 0) {
        mnvPhase = MNV_BURN;
        setMotor(3, mnvTpwm);
    } else {
        mnvActive = false;
        snprintf(reply, cap, "%s ERR nothing to do", verb);
        return false;
    }
    evtLog("MNV_START", "verb=%s n=%lu w=%u deg=%.1f burn_ms=%lu wpwm=%d tpwm=%d state=%s",
           verb, (unsigned long)mnvCount, mnvWheel, mnvDegCmd, (unsigned long)mnvBurnMs,
           mnvWpwm, mnvTpwm, stateName());
    if (expState == ST_RUNNING) runEventRow("MNV_START");
    char eb[24];
    snprintf(reply, cap, "%s OK n=%lu w=%u deg=%.1f burn_ms=%lu wpwm=%d tpwm=%d t=%lu epoch=%s",
             verb, (unsigned long)mnvCount, mnvWheel, mnvDegCmd, (unsigned long)mnvBurnMs,
             mnvWpwm, mnvTpwm, (unsigned long)mnvT0, epochStr(eb, sizeof(eb), mnvT0));
    return true;
}

// one IMU sample (bias-removed gyro, rad/s) at nowMs
static void mnvTick(float gx, float gy, float gz, uint32_t nowMs) {
    if (!mnvActive) return;
    if (mnvLastImuMs == 0) { mnvLastImuMs = nowMs; return; }
    float dt = (nowMs - mnvLastImuMs) * 0.001f;
    mnvLastImuMs = nowMs;
    const float R2D = 57.29578f;
    mnvAx += gx * dt * R2D; mnvAy += gy * dt * R2D; mnvAz += gz * dt * R2D;
    mnvRate = sqrtf(gx * gx + gy * gy + gz * gz) * R2D;
    uint32_t inPhase = nowMs - mnvPhaseT0;
    switch (mnvPhase) {
        case MNV_SLEW:
            if (mnvAngle() >= fabsf(mnvDegCmd) - mnvLeadDeg) { mnvEnterStop(); }
            else if (inPhase >= mnvSlewMax) { mnvReason = "slewmax"; mnvEnterStop(); }
            break;
        case MNV_STOP:
            if (mnvRate <= mnvStopRate || inPhase >= mnvStopMax) mnvEnterBurn();
            break;
        case MNV_BURN:
            if (inPhase >= mnvBurnMs) mnvEnd(mnvReason);
            break;
        default: break;
    }
}

// ---- battery --------------------------------------------------
static bool battRead(float* volts, int* pct) {
#if BATT_PIN < 0
    (void)volts; (void)pct; return false;
#else
    uint32_t mv = analogReadMilliVolts(BATT_PIN);
    float v = (mv / 1000.0f) * BATT_DIV_RATIO;
    int p = (int)((v - BATT_EMPTY_V) / (BATT_FULL_V - BATT_EMPTY_V) * 100.0f);
    *volts = v; *pct = constrain(p, 0, 100);
    return true;
#endif
}

// ---- IMU calibration -----------------------------------------------
// Robot must be still (any orientation). Averages N samples, then removes
// only the sensor BIAS: the accel offset is the mean minus a pure-gravity
// vector pointing the same way, so afterwards |a| reads ~9.81 m/s2 at rest
// and each axis shows its true gravity component. Gyro offset is the mean.
static void tareImu() {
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
        off_ax = off_ay = off_az = 0;   // sensor not reading gravity — leave uncorrected
    }
    off_gx = sgx / N; off_gy = sgy / N; off_gz = sgz / N;
    prefs.begin("imu", false);
    prefs.putFloat("ax", off_ax); prefs.putFloat("ay", off_ay); prefs.putFloat("az", off_az);
    prefs.putFloat("gx", off_gx); prefs.putFloat("gy", off_gy); prefs.putFloat("gz", off_gz);
    prefs.end();
}

// ---- SD ------------------------------------------------------
static void sdSelfTest(char* reply, uint16_t cap) {
    if (!sdOk) { snprintf(reply, cap, "SDTEST FAIL mount"); return; }
    const char* pat = "ZG-CHECKOUT-0123456789";
    const size_t patLen = strlen(pat);
    uint32_t t0 = millis();
    SD.remove("/zg_chk.txt");
    File f = SD.open("/zg_chk.txt", FILE_WRITE);
    if (!f) { snprintf(reply, cap, "SDTEST FAIL open"); return; }
    f.print(pat);
    f.close();
    f = SD.open("/zg_chk.txt");
    if (!f) { snprintf(reply, cap, "SDTEST FAIL reopen"); return; }
    String back = f.readString();
    f.close();
    SD.remove("/zg_chk.txt");
    if (back == pat) snprintf(reply, cap, "SDTEST OK %u %lu", (unsigned)patLen, (unsigned long)(millis() - t0));
    else             snprintf(reply, cap, "SDTEST FAIL readback");
}

// Everything worth knowing about the card before a flight, in one reply:
// capacity, what's left, what this session has written so far, and a short
// sustained-write benchmark (a run logs ~10 KB/s, so the margin is visible).
// Not while RUNNING — the card belongs to the run log then.
static void sdInfo(char* reply, uint16_t cap) {
    if (!sdOk)                  { snprintf(reply, cap, "SDINFO FAIL nosd");    return; }
    if (expState == ST_RUNNING) { snprintf(reply, cap, "SDINFO FAIL running"); return; }
    const char* type;
    switch (SD.cardType()) {
        case CARD_MMC:  type = "MMC";  break;
        case CARD_SD:   type = "SDSC"; break;
        case CARD_SDHC: type = "SDHC"; break;
        default:        type = "unknown";
    }
    uint64_t total = SD.totalBytes(), used = SD.usedBytes();

    // files + bytes in the current session folder
    uint32_t files = 0; uint64_t sessBytes = 0;
    {
        char dir[LOG_PATH_MAX];
        snprintf(dir, sizeof(dir), "/%s", sessName);
        File d = SD.open(dir);
        if (d && d.isDirectory())
            for (File e = d.openNextFile(); e; e = d.openNextFile()) {
                if (!e.isDirectory()) { files++; sessBytes += e.size(); }
                e.close();
            }
        if (d) d.close();
    }

    // 32 KB in 512 B writes, flushed — the same pattern the run log uses
    uint32_t wrKBs = 0;
    {
        static const char* SPD = "/zg_spd.bin";
        uint8_t buf[512]; memset(buf, 0x5A, sizeof(buf));
        SD.remove(SPD);
        File f = SD.open(SPD, FILE_WRITE);
        if (f) {
            uint32_t t0 = millis(), wrote = 0;
            for (int i = 0; i < 64; i++) wrote += f.write(buf, sizeof(buf));
            f.flush(); f.close();
            uint32_t dt = millis() - t0;
            if (wrote == 64 * sizeof(buf)) wrKBs = dt ? (wrote / 1024) * 1000 / dt : 9999;
            SD.remove(SPD);
        }
    }
    snprintf(reply, cap,
             "SDINFO OK type=%s card=%lu total=%lu used=%lu free=%lu sess=%s files=%lu "
             "sesskb=%lu wr=%lu errs=%lu log=%d",
             type, (unsigned long)(SD.cardSize() / 1048576ULL),
             (unsigned long)(total / 1048576ULL), (unsigned long)(used / 1048576ULL),
             (unsigned long)((total - used) / 1048576ULL), sessName,
             (unsigned long)files, (unsigned long)(sessBytes / 1024),
             (unsigned long)wrKBs, (unsigned long)sdErrs, logEnabled ? 1 : 0);
}

// ---- request handler (fires from nowlink::poll()) ---------------------
static void onText(uint8_t /*src*/, const char* line, char* reply, uint16_t cap) {
    // --- trivial ---
    if (strcmp(line, "PING") == 0) { snprintf(reply, cap, "PONG"); return; }

    if (strcmp(line, "ID?") == 0) {
        uint8_t m[6]; WiFi.macAddress(m);
        snprintf(reply, cap, "ID %u %02X:%02X:%02X:%02X:%02X:%02X %s",
                 myId, m[0], m[1], m[2], m[3], m[4], m[5], nameFromId(myId));
        return;
    }

    // --- IMU ---
    if (strcmp(line, "IMU?") == 0) {
        if (!imuOk) { snprintf(reply, cap, "IMU FAIL"); return; }
        sensors_event_t a, g, t;
        mpu.getEvent(&a, &g, &t);
        snprintf(reply, cap, "IMU %.3f %.3f %.3f %.3f %.3f %.3f %.1f",
                 a.acceleration.x - off_ax, a.acceleration.y - off_ay, a.acceleration.z - off_az,
                 g.gyro.x - off_gx, g.gyro.y - off_gy, g.gyro.z - off_gz, t.temperature);
        return;
    }
    if (strcmp(line, "TARE") == 0) {
        if (!imuOk) { snprintf(reply, cap, "TARE FAIL"); return; }
        tareImu();
        snprintf(reply, cap, "TARE OK %.3f %.3f %.3f %.4f %.4f %.4f",
                 off_ax, off_ay, off_az, off_gx, off_gy, off_gz);
        return;
    }

    // --- SD ---
    if (strcmp(line, "SD?") == 0) {
        if (!sdOk) { snprintf(reply, cap, "SD FAIL mount"); return; }
        uint64_t total = SD.totalBytes(), used = SD.usedBytes();
        snprintf(reply, cap, "SD OK %lu %lu",
                 (unsigned long)((total - used) / 1048576ULL),
                 (unsigned long)(total / 1048576ULL));
        return;
    }
    if (strcmp(line, "SDTEST") == 0) { sdSelfTest(reply, cap); return; }
    if (strcmp(line, "SDINFO") == 0) { sdInfo(reply, cap); return; }

    // --- on-board logging: session folder, status, file access ---
    // SESSION            -> report;  SESSION <name> -> switch folder (persisted in NVS)
    if (strncmp(line, "SESSION", 7) == 0 && (line[7] == 0 || line[7] == ' ')) {
        const char* a = line + 7; while (*a == ' ') a++;
        if (*a) {
            char want[SESS_MAX];
            strncpy(want, a, sizeof(want) - 1); want[sizeof(want) - 1] = 0;
            sessSanitize(want);
            if (strcmp(want, sessName) != 0) {
                evtLog("SESSION_END", "next=%s", want);
                runCloseFile();
                if (evtOpen) { evtFile.close(); evtOpen = false; }
                strcpy(sessName, want);
                sessSave();
                runIdx = 0;
                evtOpenFile();
                evtLog("SESSION", "name=%s boot=%lu", sessName, (unsigned long)bootCount);
            }
        }
        // boot + reset are here so an unexpected reset can be spotted without
        // pulling the card: if boot jumps after a motor command, that command
        // reset the board rather than the motor misbehaving.
        snprintf(reply, cap, "SESSION %s boot=%lu reset=%s runs=%u log=%d sd=%d errs=%lu",
                 sessName, (unsigned long)bootCount, resetReasonName(), runIdx,
                 logEnabled ? 1 : 0, sdOk ? 1 : 0, (unsigned long)sdErrs);
        return;
    }
    if (strcmp(line, "LOG ON") == 0 || strcmp(line, "LOG OFF") == 0) {
        logEnabled = (line[4] == 'O' && line[5] == 'N');
        if (logEnabled) evtOpenFile();
        else { runCloseFile(); if (evtOpen) { evtFile.close(); evtOpen = false; } }
        snprintf(reply, cap, "LOG %s", logEnabled ? "ON" : "OFF");
        return;
    }
    if (strncmp(line, "MARK", 4) == 0 && (line[4] == 0 || line[4] == ' ')) {
        const char* a = line + 4; while (*a == ' ') a++;
        evtLog("MARK", "%s", a);
        runEventRow("MARK");
        snprintf(reply, cap, "MARK OK");
        return;
    }
    // LS [dir] [idx] -> "L <idx> <n> <more> <name>:<size> …"  (idx pages a long listing)
    if (strncmp(line, "LS", 2) == 0 && (line[2] == 0 || line[2] == ' ')) {
        if (xferDeny("LS", nullptr, reply, cap)) return;
        char dir[LOG_PATH_MAX]; int idx = 0;
        dir[0] = 0;
        sscanf(line + 2, " %63s %d", dir, &idx);
        if (!dir[0]) snprintf(dir, sizeof(dir), "/%s", sessName);
        if (idx < 0) idx = 0;
        File d = SD.open(dir);
        if (!d) { snprintf(reply, cap, "LS ERR nodir"); return; }
        if (!d.isDirectory()) { d.close(); snprintf(reply, cap, "LS ERR notdir"); return; }
        int skipped = 0, n = 0, more = 0;
        char list[196]; uint16_t used = 0; list[0] = 0;
        for (File e = d.openNextFile(); e; e = d.openNextFile()) {
            if (e.isDirectory()) { e.close(); continue; }
            if (skipped++ < idx) { e.close(); continue; }
            // File::name() is a full path on some cores and a basename on others
            const char* nm = e.name();
            const char* slash = strrchr(nm, '/');
            if (slash) nm = slash + 1;
            char one[56];
            int k = snprintf(one, sizeof(one), "%s%s:%lu", n ? " " : "",
                             nm, (unsigned long)e.size());
            e.close();
            if (k < 0) continue;
            if (used + k >= (int)sizeof(list) - 1) { more = 1; break; }
            memcpy(list + used, one, (size_t)k); used += (uint16_t)k; list[used] = 0;
            n++;
        }
        d.close();
        snprintf(reply, cap, "L %d %d %d %s", idx, n, more, list);
        return;
    }
    {
        char path[LOG_PATH_MAX];
        if (sscanf(line, "SIZE %63s", path) == 1) {
            if (xferDeny("SIZE", path, reply, cap)) return;
            File f = SD.open(path, FILE_READ);
            if (!f) { snprintf(reply, cap, "SIZE ERR open"); return; }
            snprintf(reply, cap, "SIZE %lu", (unsigned long)f.size());
            f.close();
            return;
        }
        // CRC <path> -> "CRC <crc32> <bytes>" — whole-file checksum for verification
        if (sscanf(line, "CRC %63s", path) == 1) {
            if (xferDeny("CRC", path, reply, cap)) return;
            File f = SD.open(path, FILE_READ);
            if (!f) { snprintf(reply, cap, "CRC ERR open"); return; }
            uint8_t buf[512];
            uint32_t crc = 0, total = 0;
            int n;
            while ((n = f.read(buf, sizeof(buf))) > 0) {
                crc = crc32Update(crc, buf, (uint16_t)n);
                total += (uint32_t)n;
            }
            f.close();
            snprintf(reply, cap, "CRC %lu %lu", (unsigned long)crc, (unsigned long)total);
            return;
        }
        if (sscanf(line, "RM %63s", path) == 1) {
            // stricter than a read: never unlink a file we hold open, ever
            if (!sdOk) { snprintf(reply, cap, "RM ERR nosd"); return; }
            if (expState == ST_RUNNING) { snprintf(reply, cap, "RM ERR running"); return; }
            if ((runOpen && !strcmp(path, runPath)) || (evtOpen && !strcmp(path, evtPath))) {
                snprintf(reply, cap, "RM ERR busy"); return;
            }
            snprintf(reply, cap, "%s", SD.remove(path) ? "RM OK" : "RM ERR");
            return;
        }
    }
    // RD <path> <off> -> "D <off> <n> <base64>"; n == 0 means end of file.
    {
        char path[LOG_PATH_MAX]; unsigned long off = 0;
        if (sscanf(line, "RD %63s %lu", path, &off) == 2) {
            if (xferDeny("RD", path, reply, cap)) return;
            File f = SD.open(path, FILE_READ);
            if (!f) { snprintf(reply, cap, "RD ERR open"); return; }
            if (off && !f.seek(off)) { f.close(); snprintf(reply, cap, "RD ERR seek"); return; }
            uint8_t raw[RD_CHUNK];
            int n = f.read(raw, RD_CHUNK);
            f.close();
            if (n <= 0) { snprintf(reply, cap, "D %lu 0", off); return; }
            char b64[RD_CHUNK * 4 / 3 + 8];
            b64enc(raw, (uint16_t)n, b64);
            snprintf(reply, cap, "D %lu %d %s", off, n, b64);
            return;
        }
    }

    // --- motors ---
    int mnum, duty, ms;
    if (sscanf(line, "M%d PULSE %d %d", &mnum, &duty, &ms) == 3 && mnum >= 1 && mnum <= 3) {
        char v[4]; snprintf(v, sizeof(v), "M%d", mnum);
        if (motorsBusy(v, reply, cap, /*alsoArmed=*/false)) return;
        duty = constrain(duty, -255, 255);
        ms   = constrain(ms, 1, 2000);
        setMotor((uint8_t)mnum, duty);
        delay(ms);
        setMotor((uint8_t)mnum, 0);
        snprintf(reply, cap, "M%d OK %d", mnum, ms);
        return;
    }
    // "M <m1> <m2> <m3>"  — set all three, no timeout (use STOP / BRAKE to halt)
    int sm1, sm2, sm3;
    if (line[0] == 'M' && line[1] == ' ' && sscanf(line, "M %d %d %d", &sm1, &sm2, &sm3) == 3) {
        // leaves the motors on indefinitely, so it must not coexist with a
        // state machine that is about to drive them too
        if (motorsBusy("M", reply, cap, /*alsoArmed=*/true)) return;
        setMotor(1, constrain(sm1, -255, 255));
        setMotor(2, constrain(sm2, -255, 255));
        setMotor(3, constrain(sm3, -255, 255));
        snprintf(reply, cap, "M SET %d %d %d", sm1, sm2, sm3);
        return;
    }
    // BRIGHT              -> report live + saved
    // BRIGHT <1..255>     -> apply now, do NOT persist (try before you commit)
    // BRIGHT <1..255> SAVE-> apply and write to NVS as the power-on default
    if (strncmp(line, "BRIGHT", 6) == 0 && (line[6] == 0 || line[6] == ' ')) {
        const char* a = line + 6; while (*a == ' ') a++;
        if (*a && isdigit((unsigned char)*a)) {          // "BRIGHT SAVE" must not mean 1
            int v = atoi(a);
            bool save = (strstr(a, "SAVE") != nullptr);
            setLedBright((uint8_t)constrain(v, 1, 255), save);
        }
        snprintf(reply, cap, "BRIGHT %u saved=%u", ledBright, ledBrightSaved);
        return;
    }
    // BRAKE used to only cut the outputs, so mid-run applyStep() restarted the
    // motors at the next step boundary and the brake appeared to do nothing.
    if (strcmp(line, "BRAKE") == 0) {
        mnvAbort("stop");
        if (expState == ST_RUNNING) expEndRun(RR_STOP); else allMotorsOff();
        snprintf(reply, cap, "BRAKE OK");
        return;
    }
    if (strcmp(line, "STOP")  == 0) {
        mnvAbort("stop");
        if (expState == ST_RUNNING) expEndRun(RR_STOP); else allMotorsOff();
        snprintf(reply, cap, "STOP OK");
        return;
    }

    // --- LED ---
    // LED SHOW [n] — optionally set brightness (not persisted), then hold every
    // colour that actually means something side by side, so "can I still tell
    // magenta from yellow at this brightness?" is answered by looking at it.
    if (strncmp(line, "LED SHOW", 8) == 0 && (line[8] == 0 || line[8] == ' ')) {
        const char* a = line + 8; while (*a == ' ') a++;
        if (*a && isdigit((unsigned char)*a)) setLedBright((uint8_t)constrain(atoi(a), 1, 255), false);
        ledPalettePreview(1200);
        snprintf(reply, cap, "LED SHOW %u saved=%u", ledBright, ledBrightSaved);
        return;
    }
    if (strcmp(line, "LED TEST") == 0) {
        const CRGB seq[3] = { CRGB(120, 0, 0), CRGB(0, 120, 0), CRGB(0, 0, 120) };
        for (int i = 0; i < 3; i++) { fill_solid(leds, NUM_LEDS, seq[i]); FastLED.show(); delay(450); }
        updateLeds();
        snprintf(reply, cap, "LED OK");
        return;
    }

    // --- battery ---
    if (strcmp(line, "BATT?") == 0) {
        float v; int p;
        if (battRead(&v, &p)) snprintf(reply, cap, "BATT %.2f %d", v, p);
        else                  snprintf(reply, cap, "BATT NA");
        return;
    }

    // --- self test ---
    if (strcmp(line, "SELFTEST") == 0) {
        int pass = 0;
        if (imuOk) {
            sensors_event_t a, g, t; mpu.getEvent(&a, &g, &t);
            if (fabs(a.acceleration.z) > 3.0 && fabs(a.acceleration.z) < 20.0) pass++;
        }
        if (sdOk) { char tmp[64]; sdSelfTest(tmp, sizeof(tmp)); if (strncmp(tmp, "SDTEST OK", 9) == 0) pass++; }
        { setMotor(1, 0); setMotor(2, 0); setMotor(3, 0); pass++; }   // motor driver init OK
        snprintf(reply, cap, "SELFTEST %s %d/3", pass == 3 ? "PASS" : "FAIL", pass);
        return;
    }

    // --- link diagnostics ---
    if (strcmp(line, "LINKSTATS") == 0) {
        nowlink::Stats s = nowlink::stats();
        snprintf(reply, cap,
                 "LINKSTATS rx=%lu txcbfail=%lu retx=%lu relfail=%lu ringdrop=%lu "
                 "maxwait=%lu heap=%lu",
                 (unsigned long)s.rxFrames, (unsigned long)s.txSendCbFail,
                 (unsigned long)s.txRetransmit, (unsigned long)s.reliableFail,
                 (unsigned long)s.rxRingDrop, (unsigned long)s.maxTxWaitMs,
                 (unsigned long)ESP.getFreeHeap());
        return;
    }
    if (strcmp(line, "LINKSTATS RESET") == 0) {
        nowlink::resetStats();
        snprintf(reply, cap, "LINKSTATS RESET OK");
        return;
    }
    // LPING <seq> [pad]  -> LPONG <seq>   (pad bytes on the request are ignored)
    {
        int lpseq = 0, lppad = 0;
        if (sscanf(line, "LPING %d %d", &lpseq, &lppad) >= 1) {
            snprintf(reply, cap, "LPONG %d", lpseq);
            return;
        }
    }

    // --- flight-experiment config / autonomy ---
    if (strncmp(line, "CFG ", 4) == 0) {
        char err[40] = "";
        if (!parseCfg(line + 4, err, sizeof(err))) { snprintf(reply, cap, "CFG ERR %s", err); return; }
        // "arm=0" -> store the config only, leave the current armed/state alone.
        // Default (no arm= token, or arm=1) arms it, same as always.
        if (!hasToken(line + 4, "arm=0")) {
            armed = true; expState = ST_ARMED; belowCount = aboveCount = 0;
            lockoutActive = false; blockedLogged = false;   // deliberate arm, same as ARM
        }
        cfgBlinking = true; cfgBlinkStart = millis();   // visual "got it" — see updateLeds()
        cfgSave(); updateLeds();
        {   char d[320]; cfgDescribe(d, sizeof(d));
            evtLog("CFG", "from=base armed=%d %s", armed ? 1 : 0, d); }
        snprintf(reply, cap, "CFG OK %lu", (unsigned long)cfg.seq);
        return;
    }
    if (strcmp(line, "CFGSTAT") == 0) { cfgStatLine(reply, cap); return; }
    if (strcmp(line, "ARM") == 0) {
        uint32_t cleared = lockoutLeftMs();
        armed = true; expState = ST_ARMED; belowCount = aboveCount = 0;
        lockoutActive = false; blockedLogged = false;   // arming by hand means NOW
        cfgSave(); updateLeds();
        evtLog("ARM", "seq=%lu runs=%lu cleared_lockout_ms=%lu",
               (unsigned long)cfg.seq, (unsigned long)runCount, (unsigned long)cleared);
        snprintf(reply, cap, "ARM OK");
        return;
    }
    if (strcmp(line, "DISARM") == 0) {
        armed = false; if (expState == ST_ARMED) expState = ST_IDLE;
        cfgSave(); updateLeds();
        evtLog("DISARM", "runs=%lu", (unsigned long)runCount);
        snprintf(reply, cap, "DISARM OK");
        return;
    }
    if (strcmp(line, "GO") == 0) {          // force the sequence now (bypass the IMU trigger)
        expStartRun("manual");
        snprintf(reply, cap, "GO OK");
        return;
    }
    // BENCH -> report;  BENCH ON / BENCH OFF -> set (also applies to a run in progress)
    if (strncmp(line, "BENCH", 5) == 0 && (line[5] == 0 || line[5] == ' ')) {
        const char* a = line + 5; while (*a == ' ') a++;
        if (!strcmp(a, "ON") || !strcmp(a, "OFF")) {
            benchMode = (a[1] == 'N');
            if (expState == ST_RUNNING) ignoreExit = benchMode;
            evtLog("BENCH", "on=%d", benchMode ? 1 : 0);
        }
        snprintf(reply, cap, "BENCH %s", benchMode ? "ON" : "OFF");
        return;
    }
    // DRIFT -> report;  DRIFT ON / DRIFT OFF -> set + save (a run in progress
    // switches at once: ON cuts the motors, OFF resumes the current step)
    if (strncmp(line, "DRIFT", 5) == 0 && (line[5] == 0 || line[5] == ' ')) {
        const char* a = line + 5; while (*a == ' ') a++;
        if (!strcmp(a, "ON") || !strcmp(a, "OFF")) {
            driftMode = (a[1] == 'N');
            cfgSave();
            if (expState == ST_RUNNING) applyStep();
            evtLog("DRIFT", "on=%d", driftMode ? 1 : 0);
        }
        snprintf(reply, cap, "DRIFT %s", driftMode ? "ON" : "OFF");
        return;
    }
    if (strcmp(line, "GO MANUAL") == 0) {   // bench run: like GO, but 1 g doesn't end it — only maxms / STOP / ABORT
        expStartRun("manual-timed", true);
        snprintf(reply, cap, "GO OK");
        return;
    }
    if (strcmp(line, "ABORT") == 0) {       // disarm + stop, don't count it as a run
        mnvAbort("stop");
        if (expState == ST_RUNNING) expEndRun(RR_ABORT);
        else { armed = false; expState = ST_IDLE; allMotorsOff(); cfgSave(); updateLeds();
               evtLog("ABORT", "state=idle"); }
        snprintf(reply, cap, "ABORT OK");
        return;
    }

    // --- safety gate (safety-filtering branch) ---
    if (strcmp(line, "SAFE ON") == 0 || strcmp(line, "SAFE OFF") == 0) {
        safeMode = (line[6] == 'N');
        if (!safeMode) safeAllowed = false;   // stale verdicts die with the mode
        evtLog("SAFE", "mode=%d", safeMode ? 1 : 0);
        snprintf(reply, cap, "SAFE %s", safeMode ? "ON" : "OFF");
        return;
    }
    if (strcmp(line, "SAFE?") == 0) {
        snprintf(reply, cap,
                 "SAFE mode=%d open=%d allowed=%d age_ms=%lu seq=%lu gates=%lu vetoes=%lu",
                 safeMode ? 1 : 0, safeGateOk() ? 1 : 0, safeAllowed ? 1 : 0,
                 safeLastMs ? (unsigned long)(millis() - safeLastMs) : 0,
                 (unsigned long)safeSeq, (unsigned long)safeGates, (unsigned long)safeVetoes);
        return;
    }
    // "SGATE <seq> <maskhex>" — broadcast from the base, silent like TIMESET.
    // Mask bit: id-1 for the ZeroG fleet (ids 1..16), 16 + (id-101) for the
    // LiPo bench fleet (ids 101..116) — bench robots can be gated without
    // colliding with a flight id (realtime/safety_link.py wire_bit()).
    if (strncmp(line, "SGATE ", 6) == 0) {
        unsigned long seq = 0, mask = 0;
        int bit = (myId >= 1 && myId <= 16) ? myId - 1
                : (myId >= 101 && myId <= 116) ? 16 + (myId - 101) : -1;
        if (sscanf(line + 6, "%lu %lx", &seq, &mask) == 2 && bit >= 0) {
            safeGates++;
            // A delayed retransmit must not overwrite a newer verdict — but a
            // frame can only be a few hundred ms (a few dozen seq) old, since
            // the base rebroadcasts every 200 ms and the deadman is 600 ms. A
            // bigger backwards jump is a rebooted base restarting near seq 1,
            // and must be accepted or the gate would coast until seq caught up.
            if (seq >= safeSeq || safeSeq - seq > 50) {
                safeSeq     = seq;
                safeAllowed = (mask >> bit) & 1UL;
                safeLastMs  = millis();
            }
        }
        return;
    }

    // --- commanded maneuver (safety-filtering branch) ---
    if (strcmp(line, "EVADE?") == 0) {
        snprintf(reply, cap, "EVADE phase=%s active=%d deg=%.1f rate=%.1f ms=%lu last: %s",
                 mnvPhaseName(), mnvActive ? 1 : 0, mnvAngle(), mnvRate,
                 mnvActive ? (unsigned long)(millis() - mnvT0) : 0UL, mnvLast);
        return;
    }
    {
        int w = 0, burn = 0, wp = 200, tp = 150; float deg = 0;
        int n = sscanf(line, "EVADE %d %f %d %d %d", &w, &deg, &burn, &wp, &tp);
        if (n >= 3) { mnvStart((uint8_t)w, deg, (uint32_t)max(burn, 0), wp, tp, "EVADE", reply, cap); return; }
        n = sscanf(line, "TURN %d %f %d", &w, &deg, &wp);
        if (n >= 2) { mnvStart((uint8_t)w, deg, 0, wp, 150, "TURN", reply, cap); return; }
        n = sscanf(line, "BURN %d %d", &burn, &tp);
        if (n >= 1 && strncmp(line, "BURN ", 5) == 0) {
            mnvStart(1, 0.0f, (uint32_t)max(burn, 0), 200, tp, "BURN", reply, cap); return;
        }
    }
    if (strncmp(line, "EVCFG", 5) == 0 && (line[5] == 0 || line[5] == ' ')) {
        char buf[nowlink::NOW_PAYLOAD_MAX + 1];
        strncpy(buf, line + 5, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
        for (char* tok = strtok(buf, " "); tok; tok = strtok(nullptr, " ")) {
            char* eq = strchr(tok, '=');
            if (!eq) continue;
            *eq = 0;
            float v = atof(eq + 1);
            if      (!strcmp(tok, "lead"))    mnvLeadDeg  = constrain(v, 0.0f, 180.0f);
            else if (!strcmp(tok, "rate"))    mnvStopRate = constrain(v, 0.5f, 360.0f);
            else if (!strcmp(tok, "slewmax")) mnvSlewMax  = (uint32_t)constrain(v, 100.0f, 10000.0f);
            else if (!strcmp(tok, "stopmax")) mnvStopMax  = (uint32_t)constrain(v, 0.0f, 5000.0f);
            else if (!strcmp(tok, "stop"))    mnvStopMode = ((int)v == 2) ? 2 : 0;
        }
        snprintf(reply, cap, "EVCFG lead=%.1f rate=%.1f slewmax=%lu stopmax=%lu stop=%u",
                 mnvLeadDeg, mnvStopRate, (unsigned long)mnvSlewMax, (unsigned long)mnvStopMax, mnvStopMode);
        return;
    }

    // --- wall clock ---
    {
        if (strncmp(line, "TIMESET ", 8) == 0) { setEpochMs(parseEpochMs(line + 8)); return; }  // silent
        if (strncmp(line, "TIME ", 5) == 0 && line[5] >= '0' && line[5] <= '9') {
            setEpochMs(parseEpochMs(line + 5)); snprintf(reply, cap, "TIME OK"); return; }
    }
    if (strcmp(line, "TIME?") == 0) { char eb[24]; snprintf(reply, cap, "TIME %s", epochStr(eb, sizeof(eb), millis())); return; }

    // --- live IMU stream (drop-test verification) ---
    if (strncmp(line, "ISTREAM ON", 10) == 0) {
        int hz = 0;
        if (sscanf(line + 10, " %d", &hz) != 1 || hz <= 0) hz = 50;
        if (hz > 200) hz = 200;
        if (!imuOk) { snprintf(reply, cap, "ISTREAM FAIL no imu"); return; }
        imuStream = true; imuStreamMs = (uint16_t)(1000 / hz); lastImuStream = 0;
        snprintf(reply, cap, "ISTREAM ON %d", hz);
        return;
    }
    if (strcmp(line, "ISTREAM OFF") == 0) { imuStream = false; snprintf(reply, cap, "ISTREAM OFF"); return; }

    snprintf(reply, cap, "ERR unknown: %s", line);
}

void setup() {
    Serial.begin(115200);
    WiFi.mode(WIFI_STA);

    uint8_t m[6]; WiFi.macAddress(m);
    myId = idFromMac(m);

    FastLED.addLeds<WS2812B, LED_PIN, GRB>(leds, NUM_LEDS);
    prefs.begin("led", false);
    ledBright = prefs.getUChar("bright", LED_BRIGHT);
    prefs.end();
    if (ledBright < 1) ledBright = 1;
    ledBrightSaved = ledBright;
    FastLED.setBrightness(ledBright);
    fill_solid(leds, NUM_LEDS, CRGB::Black);
    leds[LED_ALIVE] = CRGB(55, 55, 55);  // "powered + running" the instant we can — white
    FastLED.show();

    Wire.begin();
    imuOk = mpu.begin();
    if (imuOk) {
        mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
        mpu.setGyroRange(MPU6050_RANGE_500_DEG);
        mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
    }

    SPI.begin();
    sdOk = SD.begin(SD_CS);

    prefs.begin("imu", false);   // read-write so a fresh NVS doesn't log nvs_open NOT_FOUND
    off_ax = prefs.getFloat("ax", 0); off_ay = prefs.getFloat("ay", 0);
    off_az = prefs.getFloat("az", 0); off_gx = prefs.getFloat("gx", 0);
    off_gy = prefs.getFloat("gy", 0); off_gz = prefs.getFloat("gz", 0);
    prefs.end();

    prefs.begin("boot", false);
    bootCount = prefs.getUInt("n", 0) + 1;
    prefs.putUInt("n", bootCount);
    prefs.end();
    cfgLoad();                    // restore experiment config + armed state from NVS
    sessLoad();                   // …and the session folder, so a power-cycle mid-flight
                                  // resumes logging into the same place unattended

    motorInit();
    allMotorsOff();
    updateLeds();

    if (!nowlink::begin(myId, resolveMac)) {
        Serial.printf("now_link: %s\n", nowlink::lastError());
    }
    nowlink::onText(onText);

    // one-shot clock sync at boot (best effort); otherwise the base's periodic
    // TIMESET broadcast (~5 s) picks it up.
    {
        char b[32];
        if (nowlink::requestText(nowlink::NOW_BASE_ID, "TIME?", b, sizeof(b), 400, 0) > 0 &&
            strncmp(b, "TIMESET ", 8) == 0)
            setEpochMs(parseEpochMs(b + 8));
    }
    // Announce ourselves: a power-cycled robot shows up in the dashboard's
    // table with its real state and program straight away, instead of looking
    // stale (or missing) until the next poll or discovery scan finds it.
    {
        char b[nowlink::NOW_PAYLOAD_MAX + 1];
        cfgStatLine(b, sizeof(b));
        nowlink::sendText(nowlink::NOW_BASE_ID, b, /*reliable=*/true);
    }

    Serial.printf("zerognov-agent id=%u %s (%s)  IMU=%s  SD=%s  MAC=%s\n",
                  myId, nameFromId(myId), colorFromId(myId),
                  imuOk ? "OK" : "FAIL", sdOk ? "OK" : "FAIL",
                  WiFi.macAddress().c_str());
    Serial.printf("boot=%lu cfg seq=%lu armed=%d steps=%u session=%s  (waiting for TIMESET from base)\n",
                  (unsigned long)bootCount, (unsigned long)cfg.seq, armed ? 1 : 0,
                  cfg.nSteps, sessName);

    evtOpenFile();
    evtLog("BOOT", "session=%s imu=%d sd=%d armed=%d reset=%s boot=%lu", sessName,
           imuOk ? 1 : 0, sdOk ? 1 : 0, armed ? 1 : 0, resetReasonName(),
           (unsigned long)bootCount);
    {   // spell out the config restored from NVS — nothing else on the card would
        char d[320]; cfgDescribe(d, sizeof(d));
        evtLog("CFG", "from=nvs armed=%d %s", armed ? 1 : 0, d);
    }
}

// USB console (safety-filtering branch): a robot on a laptop's USB port takes
// the same verbs the base relays, one per line, and prints the reply with a
// "> " prefix. Bench use only — nothing is plugged into a flying robot, so
// this never competes with the radio path. SGATE lines are accepted too, so
// the gate can be exercised without a base.
static void serialPoll() {
    static char buf[nowlink::NOW_PAYLOAD_MAX + 1];
    static uint16_t n = 0;
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\r') continue;
        if (c != '\n') { if (n < sizeof(buf) - 1) buf[n++] = c; continue; }
        buf[n] = 0; n = 0;
        char* s = buf; while (*s == ' ') s++;
        if (!*s) continue;
        char reply[nowlink::NOW_PAYLOAD_MAX + 1]; reply[0] = 0;
        onText(nowlink::NOW_BASE_ID, s, reply, sizeof(reply));
        Serial.printf("> %s\n", reply[0] ? reply : "(no reply)");
    }
}

void loop() {
    nowlink::poll();
    serialPoll();

    // ~100 Hz IMU sample: drives the autonomy state machine and the opt-in
    // ISTREAM push (one sensor read shared by both).
    static uint32_t lastImu = 0;
    if (imuOk && millis() - lastImu >= 10) {
        lastImu = millis();
        sensors_event_t a, g, t;
        mpu.getEvent(&a, &g, &t);
        float ax = a.acceleration.x - off_ax, ay = a.acceleration.y - off_ay, az = a.acceleration.z - off_az;
        float gx = g.gyro.x - off_gx, gy = g.gyro.y - off_gy, gz = g.gyro.z - off_gz;
        float ms2 = sqrtf(ax * ax + ay * ay + az * az);
        float ag  = ms2 / G_MS2;

        // History first, then the run row, then the state machine — so the
        // sample that ends a run is on the card before the file is closed, and
        // the sample that starts one is already in preBuf for the pre-dump.
        prePush(lastImu, ax, ay, az, gx, gy, gz, ag);
        mnvTick(gx, gy, gz, lastImu);     // commanded maneuver, if one is running
        if (expState == ST_RUNNING && runOpen && millis() - lastRunLogMs >= runLogMs) {
            lastRunLogMs = millis();
            runRow(lastImu, "RUN", ax, ay, az, gx, gy, gz, ag,
                   motorCmd[0], motorCmd[1], motorCmd[2], "");
        }

        expTick(ag);                      // state machine — threshold is in g

        if (imuStream && millis() - lastImuStream >= imuStreamMs) {
            lastImuStream = millis();
            char b[96];
            snprintf(b, sizeof(b), "ISTREAM %.3f %.3f %.3f %.4f %.4f %.4f %.3f",
                     ax, ay, az, gx, gy, gz, ms2);
            nowlink::sendText(nowlink::NOW_BASE_ID, b, /*reliable=*/false);
        }
    }

    // Safety gate: act on open/close EDGES. Closing cuts the motors now, not at
    // the next step boundary (the backstop in setMotor only shapes future
    // writes); reopening mid-run re-drives the current step so the experiment
    // resumes without waiting out the step that was vetoed.
    {
        static bool wasOpen = true;
        bool open = safeGateOk();
        if (open != wasOpen) {
            wasOpen = open;
            if (!open) {
                safeVetoes++;
                mnvAbort("gate");            // a vetoed maneuver ends here, result line says so
                if (motorOn[0] || motorOn[1] || motorOn[2]) allMotorsOff();
                if (expState == ST_RUNNING) runEventRow("SAFE_COAST");
                evtLog("SAFE_COAST", "seq=%lu age_ms=%lu allowed=%d",
                       (unsigned long)safeSeq,
                       safeLastMs ? (unsigned long)(millis() - safeLastMs) : 0,
                       safeAllowed ? 1 : 0);
            } else {
                if (expState == ST_RUNNING) { applyStep(); runEventRow("SAFE_RESUME"); }
                evtLog("SAFE_RESUME", "seq=%lu", (unsigned long)safeSeq);
            }
        }
    }

    if (runOpen && millis() - lastFlushMs >= LOG_FLUSH_MS) runFlush();
    sdRetry();

    // The lockout expiring is a state change with no event behind it, so the
    // ARMED LED has to watch for it. updateLeds() only pushes the strip when a
    // colour actually changes, and this flips at most once per run.
    {
        static bool lastReady = false;
        bool nowReady = expReady();
        if (nowReady != lastReady) { lastReady = nowReady; updateLeds(); }
    }
    // the CFG blink is timed, so step it; updateLeds() only pushes the strip
    // on an actual colour change (10 times in 1.5 s), so this is cheap
    if (cfgBlinking) updateLeds();

    delay(2);
}
