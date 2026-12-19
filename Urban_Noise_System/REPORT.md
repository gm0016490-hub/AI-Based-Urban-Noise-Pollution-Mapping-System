# Development of an AI-Based Noise Pollution Mapping and Analysis System Using Smartphone Sensor Data for Urban Environmental Monitoring

## 1. Problem and objective
Urban noise harms sleep, learning and health, yet city-wide measurement relies on a few fixed meters. Smartphones carry a microphone and GPS, so crowd-sourced readings can cover many more places and times. This project builds a system that (a) classifies noise risk, (b) recognises the noise source, (c) maps noise and finds hotspots, and (d) checks compliance with CPCB limits.

## 2. Data
1,000 readings from 12 sites in Haldia (industrial, commercial, residential and silence zones), 15-22 Nov 2026. Fields: GPS, timestamp, decibel level, five MFCC coefficients, zone type, noise source, risk level. No missing values. The data appears synthetic or generated under controlled rules, so results show the method rather than real-world performance.

Risk labels follow dB bands: Safe <55, Moderate 55-70, High 70-85, Critical >=85.

## 3. Method
- **Leakage audit.** A threshold rule on dB reproduces the labels with 100% accuracy. dB therefore cannot be a feature for a risk model that is meant to learn anything.
- **Module 1, calibrated rule.** dB to risk by threshold.
- **Module 2, risk without dB.** Random forest on MFCC1-5, zone type, hour and night flag. A gradient boosting regressor also estimates dB, then applies the rule. Coordinates and site names are excluded to avoid memorising places. Evaluated with stratified 5-fold CV and with whole locations held out (GroupKFold).
- **Module 3, source recognition.** Random forest on dB and MFCC1-5.
- **Hotspots.** DBSCAN with haversine distance, eps 300 m, min 8 points, on High/Critical readings.
- **Compliance.** CPCB ambient limits by zone and day (06-22 h) or night.

## 4. Results
- Source recognition: 96.7% accuracy (macro-F1 0.96). Heavy machinery is the weakest class (F1 0.88), mostly confused with traffic horns (13 of 126) and, less often, construction drilling (3).
- Risk without dB: 72.1% exact and 99.7% within one level. Errors are almost always to an adjacent class. Holding out whole locations gives 72.8%, so the model does not depend on memorised sites.
- dB estimate from audio features: mean error 4.6 dB, R2 0.87.
- Hotspots: 8 clusters. The strongest are Ranichak Flyover Construction (mean 86.7 dB), Haldia Dock Complex Gate (85.6 dB) and Haldia Petrochemicals Sector (85.6 dB), all dominated by heavy machinery.
- Compliance: 80% of readings exceed the CPCB limit for their zone and time. The night rate (85%) is higher than the day rate (77%). By zone: Industrial 91%, Commercial 86%, Silence zone 71%, Residential 51%. Worst sites: Haldia Dock Complex Gate (94%), Ranichak Flyover (90%), Petrochemicals Sector (89%).
- Hourly profile: noise is lowest around 02:00 and peaks in the evening (17-22 h).

## 5. Dashboard
An interactive map shows the 12 sites coloured by mean risk, a heat layer of readings, hotspot rings, filters by risk, zone and hour, a ranked site list, hourly and source charts, and a reading checker against CPCB limits.

## 6. Limitations and future work
- Synthetic-looking data with perfectly separated dB bands. Validate on real recordings from several phone models.
- Only five MFCCs and one week of data. Extract 13-20 MFCCs, spectral features and A-weighting from raw audio.
- Phone microphones differ in gain and frequency response. Calibrate against a reference sound level meter.
- Add a mobile client that records audio, extracts features on device and uploads them with GPS.
- Replace point readings with interpolated noise surfaces (kriging) once coverage is denser.
