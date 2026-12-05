# PRISM – Predictive Reliability & Intelligent Sensor Monitoring

PRISM is a Python-based EV battery thermal fault detection system. It monitors battery temperature, detects thermal faults early using machine learning, and adapts vehicle operation to temperature and charge conditions, making EV battery monitoring safer and more reliable.

## Hardware Setup 
<img width="770" height="425" alt="image" src="https://github.com/user-attachments/assets/fd915a11-4611-4bf9-b082-a69c39bd3958" />
<img width="770" height="425" alt="image" src="https://github.com/user-attachments/assets/9c0e5199-f7e6-460e-9b88-5eae6e5c8e81" />
<img width="770" height="425" alt="image" src="https://github.com/user-attachments/assets/38fd74f8-61d1-4b49-9f05-158fb981b752" />

## Software Setup 

<img width="770" height="425" alt="Software" src="https://github.com/user-attachments/assets/542ed3d4-680e-44e1-b3d8-0172217edaac" />


## 🚀 Features

- Live battery temperature monitoring using three thermocouples (T1, T2, T3)
- Arduino tab for connecting the sensors to the dashboard
- Thermal fault detection using Random Forest and XGBoost
- ML model comparison to choose the better-performing model
- Adaptive vehicle mapping based on temperature and charge conditions
- Maps section for vehicle navigation
- Friday voice assistant for hands-free control
- Python/Tkinter desktop dashboard

## 🛠️ Technologies Used

- Python, Tkinter
- Random Forest, XGBoost
- Arduino, thermocouples
- xlwings , Python Bridge 
- WESITO 36V 4.4Ah 10S2P battery pack (max 40V)
  
## 🔌 Data Acquisition

- An Arduino program reads three thermocouple temperatures (T1, T2, T3), battery voltage and current.
- The readings are sent to the PRISM dashboard for live monitoring and fault detection.
- The same readings can also be monitored in Microsoft Excel using Excel Data Streamer.


## ▶️ How to Run PRISM (Step by Step)

### 1. Requirements

**Hardware**
- Arduino board [Mega2560]
- 3 thermocouples (T1, T2, T3) 
- Voltage and current sensing
- WESITO 36V 4.4Ah 10S2P battery pack (max 40V)
- USB cable and a laptop/PC

**Software**
- Arduino IDE
- Python 3.x with the required libraries [ e.g. pyserial, scikit-learn, xgboost, pandas]
- Microsoft Excel with the Data Streamer 
### 2. Connect the Hardware
1. Fix the three thermocouples (T1, T2, T3) at different points on the battery pack.
2. Connect the thermocouples, voltage sensor and current sensor to the Arduino .
3. Connect the Arduino to the laptop with the USB cable.

### 3. Upload the Arduino Program
1. Open the Arduino IDE and open the `Trial_7.ino` file from the `Arduino` folder.
2. Select the correct board and COM port under Tools.
3. Click Upload.
4. Open the Serial Monitor and check that T1, T2, T3, voltage and current values are printing continuously.
5. Close the Serial Monitor once you've checked the values. Only one program can use the COM port at a time.

### 4. Monitor the Readings in Excel (Optional)
1. Open Excel and go to the Data tab, then Data Streamer.
2. Click Connect a Device and choose the Arduino's COM port.
3. Click Start Data. The live readings appear in the Data In sheet.
4. Use Excel charts and formulas to view and analyse the temperature, voltage and current trends.
5. Click Stop Data and disconnect the device when you're finished, so the port is free for the dashboard.

### 5. Run the PRISM Dashboard
1. Install the Python libraries: `numpy
pandas
scikit-learn
xgboost
pillow
tkintermapview
xlwings
flask
edge-tts
pygame
pyttsx3
SpeechRecognition
PyAudio
winrt-Windows.Devices.Geolocation
winrt-Windows.Foundation` .
2. Run the dashboard file: `python Trial_55.py`
3. Select the Arduino COM port in the Arduino tab and connect.
4. The dashboard now shows the live T1, T2, T3, voltage and current values.

### 6. Fault Detection
1. The Random Forest and XGBoost models classify each thermocouple reading as normal or faulty.
2. The dashboard shows the battery's thermal status, and the ML comparison shows how the two models perform.

### 7. Adaptive Vehicle Mapping
1. The system reads the current battery temperature and charge level.
2. It adjusts the vehicle operation to those conditions [add how, e.g. reduces power at high temperature].

### 8. Map Monitoring
1. Open the Maps tab in the dashboard.
2. [Add what it shows, e.g. the vehicle's location and route].

### 9. Friday Voice Assistant
1. Start Friday from the dashboard [add how, e.g. a button or a wake word].
2. Give voice commands [add examples, e.g. "show battery status"].

### 10. Stop the System
1. Close the dashboard.
2. Disconnect the Arduino and the battery pack.

## 💡 Why We Built PRISM

Battery overheating is one of the biggest safety risks in electric vehicles. We built PRISM to detect thermal problems early and help the vehicle respond automatically.

## 👥 Target Users

- EV developers and manufacturers
- E-bike and e-scooter makers
- Battery pack designers and testers
- Students and researchers

## 📌 Prototype Outcome

The PRISM prototype successfully demonstrated intelligent battery thermal monitoring on a 36V 10S2P battery pack, combining sensor data, machine learning and an easy-to-use dashboard.
