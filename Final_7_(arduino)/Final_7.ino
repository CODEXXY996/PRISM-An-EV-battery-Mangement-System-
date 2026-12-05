// ==========================================

//       EV BATTERY MONITOR

//  3 Thermocouples + Voltage + Current

//  + Relay Temperature Control

//       Excel Data Streamer

//              Arduino Mega

//   (stability-improved version v4)

// ==========================================



#include <max6675.h>





// ==========================================

//              PIN DEFINITIONS

// ==========================================





const int voltagePin = A0;

const int currentPin = A1;



// -------- RELAY (active LOW) --------

const int RELAY_PIN = 22;



// -------- THERMOCOUPLE T1 --------

const int T1_SCK = 53;

const int T1_CS  = 51;

const int T1_SO  = 49;



// -------- THERMOCOUPLE T2 --------

const int T2_SCK = 47;

const int T2_CS  = 45;

const int T2_SO  = 43;



// -------- THERMOCOUPLE T3 --------

const int T3_SCK = 41;

const int T3_CS  = 39;

const int T3_SO  = 37;



MAX6675 thermocouple1(T1_SCK, T1_CS, T1_SO);

MAX6675 thermocouple2(T2_SCK, T2_CS, T2_SO);

MAX6675 thermocouple3(T3_SCK, T3_CS, T3_SO);





// ==========================================

//              VOLTAGE SENSOR

// ==========================================



const float VCC = 5.0;

const float DIVIDER_FACTOR = 5.0;

const float BATTERY_FACTOR = 2.11;





// ==========================================

//         CURRENT SENSOR  (WCS1800)

// ==========================================



// WCS1800 = Hall effect sensor, output is ratiometric to its supply:

//   output = VCC/2 at 0 A (datasheet 2.4 - 2.6 V at 5 V)

//   typical sensitivity 60 mV/A (datasheet range 51 - 69 mV/A)

// Power it from the SAME 5 V as the Arduino so the ratio cancels out.

const float SENSITIVITY = 0.066;          // 60 mV/A



// Fine-tune against a known current: 1.0 = datasheet value.

// (The old 1.1 = 0.066 / 0.060, so it must NOT be used together

//  with SENSITIVITY 0.060, or the reading is corrected twice.)

const float CURRENT_CALIBRATION = 1.0;



// Set to -1.0 if the current sign is reversed

// (depends on which way the wire passes through the sensor hole).

const float CURRENT_DIRECTION = 1.0;



float zeroVoltage = 0.0;





// ==========================================

//     PLAUSIBILITY LIMITS (NEW IN v4)

// ==========================================



// Readings outside these limits are treated as sensor faults

// (wrong wiring, unpowered sensor, floating pin, noise glitch).

// Fine gating for SoC/SoH (e.g. 38.1-38.6 V) stays in Excel.

const float VOLT_PLAUSIBLE_MIN    = 30.0;   // V

const float VOLT_PLAUSIBLE_MAX    = 43.0;   // V

const float CURRENT_MAX_PLAUSIBLE = 3.0;    // A (absolute value)



// Add a 7th "Status" column (1 = voltage & current valid, 0 = fault).

const bool  OUTPUT_STATUS_COLUMN  = false;



float lastGoodVoltage = 0.0;

float lastGoodCurrent = 0.0;





// ==========================================

//          RELAY TEMPERATURE CONTROL

// ==========================================



// Any sensor above TEMP_OFF  -> relay OFF

// All sensors at/below TEMP_ON -> relay ON

// In between -> keep previous state

const float TEMP_OFF = 38.0;

const float TEMP_ON  = 40.0;



// If a thermocouple has no valid reading (never read, or failed for

// MAX_TEMP_FAULT_LOOPS loops in a row) -> relay OFF for safety.

const bool  FAILSAFE_OFF_ON_SENSOR_FAULT = true;

const int   MAX_TEMP_FAULT_LOOPS = 5;



// Add a "Relay" column (1 = ON, 0 = OFF) to the Excel output.

const bool  OUTPUT_RELAY_COLUMN = true;



bool relayState = true;     // start with relay ON



int faultT1 = 0;

int faultT2 = 0;

int faultT3 = 0;





// ==========================================

//          ADC STABILITY SETTINGS

// ==========================================



const int   ADC_DUMMY_READS   = 5;     // discarded reads after channel switch

const int   ADC_BLOCKS        = 5;     // median of this many block averages



// A reading outside this range means "sensor not really connected / glitch"

const float ADC_MIN_VALID     = 5.0;

const float ADC_MAX_VALID     = 1018.0;



// Retry + hold-last-good behaviour

const int   VOLTAGE_RETRIES   = 3;

const int   MAX_HOLD_LOOPS    = 5;     // hold last good value this many loops



// Current zero calibration checks

// WCS1800 zero is 2.4 - 2.6 V typical, but modules can be trimmed, so

// accept a wider window. (If the zero falls outside it, the code uses

// exactly 2.5 V and a real offset would look like a large false current.)

const float ZERO_TOLERANCE    = 0.50;  // V allowed away from VCC/2

const float ADC_STABLE_SPREAD = 4.0;   // max ADC counts spread during zeroing

const int   ZERO_ATTEMPTS     = 5;



float lastADCSpread = 0.0;



bool  firstVoltage = true;

bool  firstCurrent = true;

int   voltageBadCount = 0;

int   currentBadCount = 0;





// ==========================================

//          TEMPERATURE VALIDATION

// ==========================================



const float TEMP_VALID_MIN = -20.0;

const float TEMP_VALID_MAX = 300.0;



const int   TEMP_SAMPLES      = 3;     // reads per sensor per loop

const int   TEMP_SAMPLE_GAP   = 250;   // ms (MAX6675 needs >220 ms)





// ==========================================

//          TEMPERATURE SPIKE FILTER

// ==========================================



const float MAX_TEMP_CHANGE = 5.0;

const int   MAX_REJECTS     = 3;   // after this many "spikes", re-sync



float previousT1 = 0;

float previousT2 = 0;

float previousT3 = 0;



bool firstT1 = true;

bool firstT2 = true;

bool firstT3 = true;



int rejectT1 = 0;

int rejectT2 = 0;

int rejectT3 = 0;





// ==========================================

//        HELPER: IS TEMPERATURE VALID?

// ==========================================



bool isValidTemp(float t)

{

  if (isnan(t)) return false;

  if (t < TEMP_VALID_MIN || t > TEMP_VALID_MAX) return false;

  if (t > -0.01 && t < 0.01) return false;   // exact 0.00 = bad frame

  return true;

}





// ==========================================

//   HELPER: MEDIAN / AVERAGE OF VALID READS

// ==========================================



// Returns NAN if no valid sample exists.

float medianOfValid(float samples[], int count)

{

  float valid[TEMP_SAMPLES];

  int n = 0;



  for (int i = 0; i < count; i++)

  {

    if (isValidTemp(samples[i]))

    {

      valid[n++] = samples[i];

    }

  }



  if (n == 0) return NAN;

  if (n == 1) return valid[0];

  if (n == 2) return (valid[0] + valid[1]) / 2.0;



  // n == 3 : sort and take middle

  for (int i = 0; i < n - 1; i++)

  {

    for (int j = i + 1; j < n; j++)

    {

      if (valid[j] < valid[i])

      {

        float tmp = valid[i];

        valid[i] = valid[j];

        valid[j] = tmp;

      }

    }

  }

  return valid[n / 2];

}





// ==========================================

//        TEMPERATURE FILTER FUNCTION

// ==========================================



float filterTemperature(float newTemp,

                        float &previousTemp,

                        bool &firstReading,

                        int &rejectCount)

{

  // Invalid / no usable reading -> hold last good value

  if (!isValidTemp(newTemp))

  {

    return previousTemp;

  }



  // First VALID reading seeds the filter

  if (firstReading)

  {

    previousTemp = newTemp;

    firstReading = false;

    rejectCount = 0;

    return newTemp;

  }



  float difference = abs(newTemp - previousTemp);



  if (difference > MAX_TEMP_CHANGE)

  {

    rejectCount++;



    if (rejectCount >= MAX_REJECTS)

    {

      previousTemp = newTemp;

      rejectCount = 0;

      return newTemp;

    }



    return previousTemp;

  }



  rejectCount = 0;

  previousTemp = newTemp;

  return newTemp;

}





// ==========================================

//        HELPER: SENSOR FAULT TRACKING

// ==========================================



// Counts consecutive loops with no valid reading from a sensor.

void updateFaultCount(float rawTemp, int &faultCount)

{

  if (isValidTemp(rawTemp))

  {

    faultCount = 0;

  }

  else if (faultCount < 1000)

  {

    faultCount++;

  }

}



// A sensor is healthy if it has produced a valid reading at least

// once and has not been failing for too many loops in a row.

bool sensorHealthy(bool firstReading, int faultCount)

{

  return (!firstReading) && (faultCount < MAX_TEMP_FAULT_LOOPS);

}





// ==========================================

//        RELAY CONTROL FUNCTION

// ==========================================



void updateRelay(float t1, float t2, float t3, bool allSensorsOK)

{

  if (FAILSAFE_OFF_ON_SENSOR_FAULT && !allSensorsOK)

  {

    // Cannot trust the temperatures -> safe state

    relayState = false;

  }

  else if (t1 > TEMP_OFF || t2 > TEMP_OFF || t3 > TEMP_OFF)

  {

    // ANY sensor too hot -> OFF

    relayState = false;

  }

  else if (t1 <= TEMP_ON && t2 <= TEMP_ON && t3 <= TEMP_ON)

  {

    // ALL sensors cool -> ON

    relayState = true;

  }

  // else: between TEMP_ON and TEMP_OFF -> keep previous state



  // Active LOW relay: LOW = ON, HIGH = OFF

  digitalWrite(RELAY_PIN, relayState ? LOW : HIGH);

}





// ==========================================

//        HELPER: STABLE ADC READING

// ==========================================



// Discards dummy reads after the channel switch, splits the samples

// into blocks, averages each block, and returns the MEDIAN of the

// block averages. One bad block cannot corrupt the result.

float readAveragedADC(int pin, int samples)

{

  // Dummy reads + settle time after multiplexer channel switch

  for (int i = 0; i < ADC_DUMMY_READS; i++)

  {

    analogRead(pin);

    delay(1);

  }



  int perBlock = samples / ADC_BLOCKS;

  if (perBlock < 1) perBlock = 1;



  float blocks[ADC_BLOCKS];



  for (int b = 0; b < ADC_BLOCKS; b++)

  {

    long total = 0;



    for (int i = 0; i < perBlock; i++)

    {

      total += analogRead(pin);

      delayMicroseconds(200);

    }



    blocks[b] = total / (float)perBlock;

  }



  // Sort block averages (small insertion sort)

  for (int i = 1; i < ADC_BLOCKS; i++)

  {

    float key = blocks[i];

    int j = i - 1;



    while (j >= 0 && blocks[j] > key)

    {

      blocks[j + 1] = blocks[j];

      j--;

    }

    blocks[j + 1] = key;

  }



  lastADCSpread = blocks[ADC_BLOCKS - 1] - blocks[0];



  return blocks[ADC_BLOCKS / 2];

}





// ==========================================

//        HELPER: IS ADC VALUE VALID?

// ==========================================



bool isValidADC(float adc)

{

  if (isnan(adc)) return false;

  if (adc < ADC_MIN_VALID || adc > ADC_MAX_VALID) return false;

  return true;

}





// ==========================================

//        HELPER: VALID VOLTAGE ADC

// ==========================================



// Retries a few times. Returns NAN if every attempt was invalid.

float readValidVoltageADC()

{

  for (int attempt = 0; attempt < VOLTAGE_RETRIES; attempt++)

  {

    float adc = readAveragedADC(voltagePin, 50);



    if (isValidADC(adc))

    {

      return adc;

    }



    delay(20);

  }



  return NAN;

}





// ==========================================

//                  SETUP

// ==========================================



void setup()

{

  Serial.begin(9600);



  // Set the relay level BEFORE making the pin an output

  // so the relay does not glitch when the board resets.

  digitalWrite(RELAY_PIN, LOW);      // relay ON (active LOW)

  pinMode(RELAY_PIN, OUTPUT);



  pinMode(voltagePin, INPUT);

  pinMode(currentPin, INPUT);



  // Keep motor/load OFF during startup.

  // Also gives MAX6675 chips and sensors time to power up and stabilise.

  delay(3000);



  // ========================================

  //       ZERO CURRENT CALIBRATION

  // ========================================



  // Fallback if calibration never looks valid: ideal zero (VCC/2)

  zeroVoltage = VCC / 2.0;



  for (int attempt = 0; attempt < ZERO_ATTEMPTS; attempt++)

  {

    float averageADC = readAveragedADC(currentPin, 1000);



    float candidate = (averageADC * VCC) / 1023.0;



    bool nearMidpoint = abs(candidate - (VCC / 2.0)) <= ZERO_TOLERANCE;

    bool steady       = lastADCSpread <= ADC_STABLE_SPREAD;



    if (isValidADC(averageADC) && nearMidpoint && steady)

    {

      zeroVoltage = candidate;

      break;

    }



    // Load probably ON or sensor not ready -> wait and try again

    delay(500);

  }



  // Excel Data Streamer header

  Serial.print("T1,T2,T3,Voltage,Current");

  if (OUTPUT_RELAY_COLUMN)  Serial.print(",Relay");

  if (OUTPUT_STATUS_COLUMN) Serial.print(",Status");

  Serial.println();

}





// ==========================================

//                   LOOP

// ==========================================



void loop()

{



  // ========================================

  //          THERMOCOUPLE READINGS

  // ========================================



  float s1[TEMP_SAMPLES];

  float s2[TEMP_SAMPLES];

  float s3[TEMP_SAMPLES];



  for (int i = 0; i < TEMP_SAMPLES; i++)

  {

    s1[i] = thermocouple1.readCelsius();

    s2[i] = thermocouple2.readCelsius();

    s3[i] = thermocouple3.readCelsius();



    delay(TEMP_SAMPLE_GAP);

  }



  float rawT1 = medianOfValid(s1, TEMP_SAMPLES);

  float rawT2 = medianOfValid(s2, TEMP_SAMPLES);

  float rawT3 = medianOfValid(s3, TEMP_SAMPLES);



  float T1 = filterTemperature(rawT1, previousT1, firstT1, rejectT1);

  float T2 = filterTemperature(rawT2, previousT2, firstT2, rejectT2);

  float T3 = filterTemperature(rawT3, previousT3, firstT3, rejectT3);



  // Track sensor health (used only by the relay fail-safe)

  updateFaultCount(rawT1, faultT1);

  updateFaultCount(rawT2, faultT2);

  updateFaultCount(rawT3, faultT3);



  bool allSensorsOK = sensorHealthy(firstT1, faultT1) &&

                      sensorHealthy(firstT2, faultT2) &&

                      sensorHealthy(firstT3, faultT3);





  // ========================================

  //          RELAY TEMPERATURE CONTROL

  // ========================================



  updateRelay(T1, T2, T3, allSensorsOK);





  // ========================================

  //          BATTERY VOLTAGE

  // ========================================



  float batteryVoltage = 0.0;

  bool  voltageOK = false;



  float voltageADC = readValidVoltageADC();



  if (!isnan(voltageADC))

  {

    // Arduino pin voltage

    float pinVoltage = voltageADC * (VCC / 1023.0);



    // Voltage after divider

    float measuredVoltage = pinVoltage * DIVIDER_FACTOR;



    // Actual battery voltage

    float candidateVoltage = measuredVoltage * BATTERY_FACTOR;



    // Plausibility check (rejects wiring / floating-pin readings)

    if (candidateVoltage >= VOLT_PLAUSIBLE_MIN &&

        candidateVoltage <= VOLT_PLAUSIBLE_MAX)

    {

      voltageOK = true;

      batteryVoltage = candidateVoltage;

    }

  }



  if (voltageOK)

  {

    voltageBadCount = 0;

    lastGoodVoltage = batteryVoltage;

    firstVoltage = false;

  }

  else

  {

    if (voltageBadCount < 1000) voltageBadCount++;



    if (!firstVoltage && voltageBadCount <= MAX_HOLD_LOOPS)

    {

      // Short glitch: hold last good value

      batteryVoltage = lastGoodVoltage;

    }

    else

    {

      // Persistent fault / battery off: report 0 (Excel will not

      // calculate SoC/SoH from this)

      batteryVoltage = 0.0;

    }

  }





  // ========================================

  //              CURRENT  (WCS1800)

  // ========================================



  float current = 0.0;

  bool  currentOK = false;



  float currentADC = readAveragedADC(currentPin, 100);



  if (isValidADC(currentADC))

  {

    // ADC -> sensor voltage

    float currentVoltage = currentADC * (VCC / 1023.0);



    // Sensor voltage -> raw current
    float currentRaw = (currentVoltage - zeroVoltage) / SENSITIVITY;

    // Preserve the configured current direction and calibration
    float candidateCurrent = CURRENT_DIRECTION * currentRaw * CURRENT_CALIBRATION;

    // Apply the 1.08 correction only when the current magnitude is <= 0.5 A
    if (abs(candidateCurrent) <= 0.5)
    {
      candidateCurrent *= 1.1;
    }

    // Plausibility check (rejects unpowered / mis-wired sensor)

    if (abs(candidateCurrent) <= CURRENT_MAX_PLAUSIBLE)

    {

      currentOK = true;

      current = candidateCurrent;

    }

  }



  if (currentOK)

  {

    currentBadCount = 0;

    lastGoodCurrent = current;

    firstCurrent = false;

  }

  else

  {

    if (currentBadCount < 1000) currentBadCount++;



    if (!firstCurrent && currentBadCount <= MAX_HOLD_LOOPS)

    {

      // Short glitch: hold last good value

      current = lastGoodCurrent;

    }

    else

    {

      // Persistent fault: report 0, never a fake large current

      current = 0.0;

    }

  }



  // Remove very small noise around zero

  if (abs(current) < 0.10)

  {

    current = 0.0;

  }





  // ========================================

  //       EXCEL DATA STREAMER OUTPUT

  // ========================================



  Serial.print(T1, 2);

  Serial.print(",");



  Serial.print(T2, 2);

  Serial.print(",");



  Serial.print(T3, 2);

  Serial.print(",");



  Serial.print(batteryVoltage, 2);

  Serial.print(",");



  Serial.print(current, 3);



  if (OUTPUT_RELAY_COLUMN)

  {

    Serial.print(",");

    Serial.print(relayState ? 1 : 0);

  }



  if (OUTPUT_STATUS_COLUMN)

  {

    Serial.print(",");

    Serial.print((voltageOK && currentOK) ? 1 : 0);

  }



  Serial.println();





  // ========================================

  //   ~1 SECOND INTERVAL

  // ========================================



  delay(150);

}