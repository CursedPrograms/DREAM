#include <Adafruit_NeoPixel.h>
#include <SoftwareSerial.h>
#include "DFRobot_C4001.h"
#include "talk_bf.h"   // the fleet's Brainfuck talking (see TALKING below)

// Pin definitions
const int PIR_PIN    = 4;
const int BUZZER_PIN = 3;
const int RGB_PIN    = 6;
const int NUM_PIXELS = 40;

Adafruit_NeoPixel rgb = Adafruit_NeoPixel(NUM_PIXELS, RGB_PIN, NEO_GRB + NEO_KHZ800);

// mmWave presence + ranging sensor (DFRobot C4001 / SEN0609), run in
// eSpeedMode so we get distance/speed over UART instead of just a bare
// presence pin. Sensor TX -> pin 9, Sensor RX -> pin 10.
const uint8_t MMWAVE_RX_PIN = 9;
const uint8_t MMWAVE_TX_PIN = 10;
SoftwareSerial mmwaveSerial(MMWAVE_RX_PIN, MMWAVE_TX_PIN);
DFRobot_C4001_UART radar(&mmwaveSerial, 9600);

unsigned long lastRangePrint = 0;
const unsigned long RANGE_PRINT_INTERVAL = 500; // ms between "RANGE" prints
bool lastPresenceState = false; // mmWave target-present edge, for PRESENT/ABSENT prints
bool radarReady = false; // set once radar.begin() succeeds in setup() — see there

// Alarm settings — driven by the PIR only. The mmWave sensor is reserved for
// DREAM's sleep/wake + distance sensing (PRESENT/ABSENT/RANGE below) and never
// triggers the alarm.
const unsigned long ALARM_DURATION = 2500;
const unsigned long TONE_DURATION  = 2000;

bool alarmEnabled    = true; // toggled by "ALARM ON"/"ALARM OFF" over serial; default on
bool alarmActive     = false;
unsigned long alarmStart  = 0;
bool toneActive      = false;
unsigned long toneStart   = 0;
bool lastMotionState = LOW;

// Only let a PIR edge start a new alarm if it's been at least this long
// since the last one fired, i.e. we haven't seen a human in a while.
const unsigned long TRIGGER_COOLDOWN = 300000UL; // 5 minutes
unsigned long lastTriggerTime = 0;
bool haveTriggeredOnce = false;

// PIRs commonly glitch HIGH for the first 10-60s after power-up while they
// calibrate. Without this, that glitch fires the alarm at boot and burns
// the whole TRIGGER_COOLDOWN before anyone's actually walked in.
const unsigned long PIR_WARMUP_MS = 30000; // 30s
unsigned long bootTime = 0;

// Alarm pulsing
bool buzzerOn = false;
unsigned long lastPulse = 0;
const unsigned long PULSE_INTERVAL = 200;

// Rainbow state
uint16_t rainbowHue = 0;
unsigned long lastRainbow = 0;
const unsigned long RAINBOW_INTERVAL = 20; // ms between rainbow steps (lower = faster)

// Manual RGB override — voice-controlled via "RGB <COLOR>"/"RGB OFF"/"RGB
// RAINBOW" over serial. While true, the idle rainbow animation is suppressed
// and the pixels hold whatever solid color was last requested. Note the
// alarm/buzzer effects below still take priority and will overwrite the
// pixels for their duration regardless of manualRGB.
bool manualRGB = false;

struct NamedColor { const char* name; uint8_t r, g, b; };
const NamedColor RGB_COLOR_TABLE[] = {
  {"RED",    255, 0,   0},
  {"GREEN",  0,   255, 0},
  {"BLUE",   0,   0,   255},
  {"YELLOW", 255, 255, 0},
  {"ORANGE", 255, 80,  0},
  {"PURPLE", 160, 0,   255},
  {"PINK",   255, 20,  120},
  {"CYAN",   0,   255, 255},
  {"WHITE",  255, 255, 255},
};
const int RGB_COLOR_COUNT = sizeof(RGB_COLOR_TABLE) / sizeof(RGB_COLOR_TABLE[0]);

void setRGB(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < NUM_PIXELS; i++) rgb.setPixelColor(i, rgb.Color(r, g, b));
  rgb.show();
}

void updateRainbow() {
  if (millis() - lastRainbow < RAINBOW_INTERVAL) return;
  lastRainbow = millis();

  // Spread the hue across all pixels for a flowing wave effect
  for (int i = 0; i < NUM_PIXELS; i++) {
    uint16_t pixelHue = rainbowHue + (i * 65536L / NUM_PIXELS);
    rgb.setPixelColor(i, rgb.gamma32(rgb.ColorHSV(pixelHue)));
  }
  rgb.show();

  rainbowHue += 256; // increment; wraps naturally at 65536
}

// ---- PONG on the 8x5 NeoPixel shield ----
// "RGB PONG": she plays both paddles herself, as a light show.
// "PONG UP" / "PONG DOWN": you take the left paddle (cyan); she plays the right (pink).
//   PONG_HUMAN_TIMEOUT without a key and she takes your paddle back.
// "PONG STOP", or any other RGB command: back to normal.
// Prints PONG_MODE PLAYER/AUTO, PONG_POINT <YOU|DREAM> <you> <dream>, PONG_WIN <YOU|DREAM>.
const uint8_t GRID_W = 8, GRID_H = 5;   // the shield: 8 across, 5 down, pixel 0 top-left
const bool GRID_SERPENTINE = false;     // true if the rows zig-zag
const bool GRID_FLIP_X = false;         // true if left and right come out mirrored
const bool GRID_FLIP_Y = false;         // true if up and down come out mirrored
const int8_t PONG_PAD = 2;              // paddle height
const uint8_t PONG_WIN = 5;             // points to win a game
const unsigned long PONG_HUMAN_TIMEOUT = 15000;
const unsigned long PONG_START_MS = 230, PONG_FASTEST_MS = 90;

bool pongOn = false, pongHuman = false, pongResetPending = false;
int8_t padL = 1, padR = 1, ballX = 3, ballY = 2, ballDX = 1, ballDY = 1;
uint8_t scoreYou = 0, scoreDream = 0;
int8_t pongWinner = 0;                  // during the win flash: -1 you, 1 DREAM
unsigned long pongLast = 0, pongStepMs = PONG_START_MS, pongPauseUntil = 0, pongHumanLast = 0;

uint16_t gridIndex(int8_t x, int8_t y) {
  if (GRID_FLIP_X) x = GRID_W - 1 - x;
  if (GRID_FLIP_Y) y = GRID_H - 1 - y;
  if (GRID_SERPENTINE && (y & 1)) x = GRID_W - 1 - x;
  return y * GRID_W + x;
}

void pongBlip(unsigned int hz, unsigned int ms) {
  // the alarm, the manual tone and her Brainfuck talking own the buzzer while they're on
  if (!alarmActive && !toneActive && talkUtterance < 0 && !talkMuted) tone(BUZZER_PIN, hz, ms);
}

void pongServe(int8_t toward) {
  ballX = toward < 0 ? GRID_W / 2 : GRID_W / 2 - 1;
  ballY = random(GRID_H);
  ballDX = toward;
  ballDY = random(2) ? 1 : -1;
  pongStepMs = PONG_START_MS;
}

void pongStart() {
  pongOn = true; pongHuman = false; pongResetPending = false; pongWinner = 0;
  scoreYou = scoreDream = 0;
  padL = padR = (GRID_H - PONG_PAD) / 2;
  pongServe(random(2) ? 1 : -1);
  pongPauseUntil = millis() + 600;
  Serial.println("RGB_STATE PONG");
}

void pongStop() {
  pongOn = false; pongHuman = false;
}

// She chases the ball when it's coming her way; skill = chance per step that she moves right.
void pongAI(int8_t &pad, bool right, uint8_t skill) {
  bool coming = right ? ballDX > 0 : ballDX < 0;
  int8_t target = coming ? ballY : GRID_H / 2;   // not coming: drift back to the middle
  if ((uint8_t)random(100) >= skill) return;
  if (target < pad) pad--;
  else if (target > pad + PONG_PAD - 1) pad++;
  pad = constrain(pad, 0, GRID_H - PONG_PAD);
}

void pongPoint(bool dreamScored) {
  if (dreamScored) scoreDream++; else scoreYou++;
  Serial.print("PONG_POINT "); Serial.print(dreamScored ? "DREAM " : "YOU ");
  Serial.print(scoreYou); Serial.print(' '); Serial.println(scoreDream);
  pongBlip(dreamScored ? 220 : 880, 250);
  if (scoreDream >= PONG_WIN || scoreYou >= PONG_WIN) {
    pongWinner = dreamScored ? 1 : -1;
    Serial.print("PONG_WIN "); Serial.println(dreamScored ? "DREAM" : "YOU");
    pongResetPending = true;
    pongPauseUntil = millis() + 3000;
  } else {
    pongPauseUntil = millis() + 1000;
  }
  pongServe(dreamScored ? -1 : 1);   // the ball goes to whoever just missed
}

void pongStep() {
  pongAI(padR, true, pongHuman ? 72 : 88);
  if (!pongHuman) pongAI(padL, false, 88);

  int8_t ny = ballY + ballDY;
  if (ny < 0 || ny >= GRID_H) { ballDY = -ballDY; ny = ballY + ballDY; pongBlip(600, 15); }
  int8_t nx = ballX + ballDX;
  if (nx <= 0 || nx >= GRID_W - 1) {
    int8_t pad = nx <= 0 ? padL : padR;
    if (ny >= pad && ny < pad + PONG_PAD) {          // hit: back it goes, faster
      ballDX = -ballDX;
      ballDY = (ny == pad) ? -1 : 1;                 // the edge you hit it with sends it that way
      if (random(4) == 0) ballDY = 0;                // now and then a straight one
      ballY = constrain(ny, 0, GRID_H - 1);
      if (pongStepMs > PONG_FASTEST_MS) pongStepMs -= 12;
      pongBlip(1200, 20);
      return;
    }
    pongPoint(nx <= 0);                              // missed: past the left = DREAM scores
    return;
  }
  ballX = nx; ballY = ny;
}

void pongDraw() {
  const uint32_t you = rgb.Color(0, 170, 255), dream = rgb.Color(255, 20, 120), ball = rgb.Color(255, 255, 255);
  rgb.clear();
  unsigned long now = millis();
  if (now < pongPauseUntil) {
    if (pongWinner) {                                // the winner's colour, flashing
      if ((now / 200) % 2) for (int i = 0; i < NUM_PIXELS; i++) rgb.setPixelColor(i, pongWinner > 0 ? dream : you);
    } else {                                         // the score, as two bars
      for (int8_t i = 0; i < scoreYou && i < GRID_H; i++) rgb.setPixelColor(gridIndex(1, GRID_H - 1 - i), you);
      for (int8_t i = 0; i < scoreDream && i < GRID_H; i++) rgb.setPixelColor(gridIndex(GRID_W - 2, GRID_H - 1 - i), dream);
    }
  } else {
    for (int8_t i = 0; i < PONG_PAD; i++) {
      rgb.setPixelColor(gridIndex(0, padL + i), you);
      rgb.setPixelColor(gridIndex(GRID_W - 1, padR + i), dream);
    }
    rgb.setPixelColor(gridIndex(ballX, ballY), ball);
  }
  rgb.show();
}

void pongUpdate() {
  unsigned long now = millis();
  if (pongHuman && now - pongHumanLast > PONG_HUMAN_TIMEOUT) {
    pongHuman = false;
    Serial.println("PONG_MODE AUTO");
  }
  if (pongResetPending && now >= pongPauseUntil) {
    pongResetPending = false; pongWinner = 0;
    scoreYou = scoreDream = 0;
  }
  bool paused = now < pongPauseUntil;
  if (now - pongLast < (paused ? 100 : pongStepMs)) return;
  pongLast = now;
  if (!paused) pongStep();
  pongDraw();
}

void pongMove(int8_t dir) {
  if (!pongOn) pongStart();
  manualRGB = false;
  if (!pongHuman) {                                  // you take over: a fresh game
    pongHuman = true;
    scoreYou = scoreDream = 0; pongWinner = 0; pongResetPending = false;
    pongPauseUntil = millis() + 600;
    Serial.println("PONG_MODE PLAYER");
  }
  pongHumanLast = millis();
  padL = constrain(padL + dir, 0, GRID_H - PONG_PAD);
  pongDraw();
}

// Gate for the PIR-triggered alarm. Ignores the request if the alarm has
// been switched off, we're already alarming, or we triggered too recently
// (see TRIGGER_COOLDOWN above).
void triggerAlarm() {
  unsigned long now = millis();

  if (!alarmEnabled) return;
  if (now - bootTime < PIR_WARMUP_MS) return; // let the PIR settle first
  if (alarmActive) return;
  if (haveTriggeredOnce && (now - lastTriggerTime < TRIGGER_COOLDOWN)) return;

  Serial.println("MOTION");
  alarmActive = true;
  alarmStart  = now;
  buzzerOn    = false;
  lastPulse   = now;
  setRGB(255, 0, 0);

  lastTriggerTime   = now;
  haveTriggeredOnce = true;
}

void setup() {
  pinMode(PIR_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  Serial.begin(9600);

  bootTime = millis();
  randomSeed(analogRead(A0));   // A0 is unused: its noise makes every Pong game different
  lastMotionState = digitalRead(PIR_PIN); // don't treat the boot state as an edge

  rgb.begin();
  rgb.setBrightness(100);
  setRGB(0, 0, 0);

  // Retry the mmWave sensor for a few seconds, then give up and move on —
  // it used to retry here forever, which meant a disconnected/unresponsive
  // radar module silently blocked loop() from ever running at all, taking
  // the PIR alarm, the RGB lights, and every serial command down with it.
  // radarReady gates the mmWave-only code in loop() below; everything else
  // now runs regardless of whether the radar ever comes up.
  unsigned long radarDeadline = millis() + 5000;
  while (!radarReady && millis() < radarDeadline) {
    radarReady = radar.begin();
    if (!radarReady) delay(200);
  }
  if (radarReady) {
    radar.setSensorMode(eSpeedMode);
    // min/max range in cm (30cm~10m), threshold is a dimensionless 0.1 unit
    radar.setDetectThres(/*min*/ 30, /*max*/ 1000, /*thres*/ 10);
  } else {
    Serial.println("RADAR_ERROR init failed — mmWave disabled, alarm/RGB still active");
  }
}

// ---- TALKING: the fleet's conversations, in Brainfuck ----
// "TALK:<u>" says utterance u (0-6 phrases, 7-13 replies; see talk_bf.h):
// a Brainfuck program that prints the words, beeped one tone per symbol.
// TALK_VOICE_PCT pitches it to DREAM's voice (deep and slow).
const uint8_t TALK_VOICE_PCT = 60;

void loop() {
  talkStep(BUZZER_PIN, TALK_VOICE_PCT);

  // --------- Alarm: PIR edge only ---------
  int motionState = digitalRead(PIR_PIN);
  if (motionState == HIGH && lastMotionState == LOW) {
    triggerAlarm();
  }
  lastMotionState = motionState;

  // --------- DREAM sleep/wake + distance: mmWave only ---------
  // Never touches the alarm. PRESENT/ABSENT mark presence edges (DREAM
  // wakes on PRESENT while asleep); RANGE streams while a target is in
  // view so DREAM knows how far away they are. Skipped entirely if the
  // sensor never came up in setup() — see radarReady.
  if (radarReady) {
    uint8_t targetCount = radar.getTargetNumber();
    bool present = targetCount > 0;
    if (present != lastPresenceState) {
      Serial.println(present ? "PRESENT" : "ABSENT");
      lastPresenceState = present;
    }
    if (present && millis() - lastRangePrint >= RANGE_PRINT_INTERVAL) {
      lastRangePrint = millis();
      Serial.print("RANGE ");
      Serial.print(radar.getTargetRange());
      Serial.println(" m");
    }
  }

  // --------- Motion alarm (pulsing) ---------
  if (alarmActive) {
    if (millis() - alarmStart < ALARM_DURATION) {
      if (millis() - lastPulse >= PULSE_INTERVAL) {
        lastPulse = millis();
        buzzerOn  = !buzzerOn;
        if (buzzerOn) {
          tone(BUZZER_PIN, 1000);
          setRGB(255, 0, 0);
        } else {
          noTone(BUZZER_PIN);
          setRGB(0, 0, 0);
        }
      }
    } else {
      alarmActive = false;
      noTone(BUZZER_PIN);
      setRGB(0, 255, 0); // green = all clear
    }
  }

  // --------- Serial command ---------
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.equalsIgnoreCase("WHO")) {
      Serial.println("I am Dream");
    } else if (cmd.startsWith("TALK:")) {
      // the alarm and the manual tone own the buzzer while they're on
      if (!alarmActive && !toneActive) talkStart(cmd.substring(5).toInt());
    } else if (cmd.equalsIgnoreCase("BUZZER")) {
      toneActive = true;
      toneStart  = millis();
      tone(BUZZER_PIN, 1500);
      setRGB(255, 165, 0);
    } else if (cmd.equalsIgnoreCase("ALARM ON")) {
      alarmEnabled = true;
      Serial.println("ALARM_STATE ON");
    } else if (cmd.equalsIgnoreCase("ALARM OFF")) {
      alarmEnabled = false;
      if (alarmActive) {
        alarmActive = false;
        noTone(BUZZER_PIN);
        setRGB(0, 0, 0);
      }
      Serial.println("ALARM_STATE OFF");
    } else if (cmd.equalsIgnoreCase("RGB PONG")) {
      manualRGB = false;
      pongStart();
    } else if (cmd.equalsIgnoreCase("PONG UP")) {
      pongMove(-1);
    } else if (cmd.equalsIgnoreCase("PONG DOWN")) {
      pongMove(1);
    } else if (cmd.equalsIgnoreCase("PONG STOP")) {
      pongStop();
      manualRGB = false;
      Serial.println("RGB_STATE RAINBOW");
    } else if (cmd.equalsIgnoreCase("RGB OFF")) {
      pongStop();
      manualRGB = true;
      setRGB(0, 0, 0);
      Serial.println("RGB_STATE OFF");
    } else if (cmd.equalsIgnoreCase("RGB RAINBOW")) {
      pongStop();
      manualRGB = false;
      Serial.println("RGB_STATE RAINBOW");
    } else if (cmd.startsWith("RGB ") || cmd.startsWith("rgb ")) {
      String colorName = cmd.substring(4);
      colorName.trim();
      bool matched = false;
      for (int i = 0; i < RGB_COLOR_COUNT; i++) {
        if (colorName.equalsIgnoreCase(RGB_COLOR_TABLE[i].name)) {
          pongStop();
          manualRGB = true;
          setRGB(RGB_COLOR_TABLE[i].r, RGB_COLOR_TABLE[i].g, RGB_COLOR_TABLE[i].b);
          Serial.print("RGB_STATE ");
          Serial.println(RGB_COLOR_TABLE[i].name);
          matched = true;
          break;
        }
      }
      if (!matched) Serial.println("RGB_ERROR unknown color");
    }
  }

  // --------- Manual tone (2s) ---------
  if (toneActive) {
    if (millis() - toneStart >= TONE_DURATION) {
      toneActive = false;
      noTone(BUZZER_PIN);
      setRGB(0, 0, 0);
    }
  }

  // --------- Pong, or the idle rainbow ---------
  if (!alarmActive && !toneActive) {
    if (pongOn) pongUpdate();
    else if (!manualRGB) updateRainbow();
  }
}
