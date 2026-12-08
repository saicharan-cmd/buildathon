# TrafficLens AI

AI traffic intelligence dashboard for Hyderabad: number-plate detection
(ANPR), live detection records, camera network map, traffic analytics,
vehicle search, alerts, and weather + air-quality (AQI) insights.

- **Live dashboard:** https://buildathon-dashboard.onrender.com/
- **Live backend API:** https://buildathon-backend-gjne.onrender.com/
- **Repository:** https://github.com/saicharan-cmd/buildathon

## How it works

```text
Traffic video file / webcam / RTSP camera
        |
        v
YOLOv8 plate detection + EasyOCR  (anpr-backend/app/yolo_pipeline.py)
        |  POST /api/detections
        v
FastAPI + PostgreSQL backend      (anpr-backend/app/)
        |
        v
TrafficLens AI dashboard          (dashboard/dashboard.html)
```

The dashboard only displays data. New detections appear when the
pipeline is running with a video source. No laptop camera is needed:
the pipeline uses a sample traffic video file
(`anpr-backend/sample-traffic.mp4`) by default. Generate it once with
`python make_sample_traffic.py` from `anpr-backend` (OpenCV only).

## Features

- Live dashboard with camera status, detection counts and latest plates
- Detection records with plate/camera/date/vehicle filters and CSV export
- Camera network map for the registered Hyderabad and Bhubaneswar areas
- **Weather + AQI panel in the map area** (see below)
- Traffic analytics: hourly/daily trends, per-camera detections, insights
- Vehicle search by plate, with sighting history
- Alert center for watched plates
- Demo Mode: sample detections in the browser when no camera is running
  (clearly labelled DEMO, nothing is saved to the backend)
- Sample traffic video feed on the Camera Network page

## Weather + AQI and low-AQI route

The map area includes one compact **Weather + AQI** panel. It uses the
free [Open-Meteo](https://open-meteo.com/) APIs, which need no API key:

- Air quality: `https://air-quality-api.open-meteo.com/v1/air-quality`
  (US AQI, PM2.5, PM10 for each camera area)
- Weather: `https://api.open-meteo.com/v1/forecast`
  (temperature, humidity, wind for the selected city)

The **low-AQI route** lists the cleaner camera areas first, sorted by
US AQI and then by detection count (less traffic first). It is an
area-level suggestion, not turn-by-turn navigation: Open-Meteo air
quality comes from a coarse model grid, not street-level sensors.
Weather/AQI data: Open-Meteo (CC BY 4.0).

## Cameras

Hyderabad (this repo's backend): HYD01 Hitech City, HYD02 Gachibowli,
HYD03 Kukatpally (offline), HYD04 Banjara Hills, HYD05 Begumpet,
HYD06 Secunderabad, HYD07 Charminar, HYD08 LB Nagar.

The currently deployed backend also returns three Bhubaneswar cameras
(CAM01 Patia Junction, CAM02 Jaydev Vihar, CAM03 KIIT Square), so the
live dashboard shows 11 registered cameras: 9 online, 2 offline.
These are registered camera areas in code, not live video feeds.

Sample plates in the demo video: `TS09EX1234`, `TS10AB1234`,
`TS11CD5678`.

## Run locally

First time: see [SETUP.md](SETUP.md). The plate model is not in the
repo; place it at `anpr-backend/models/yolov8-plate.pt`
(download: https://huggingface.co/Babblu2821/alpr-plate-detector/resolve/main/best.pt).

```powershell
# Terminal 1 - backend (from anpr-backend)
uvicorn app.main:app --reload

# Terminal 2 - generate the sample traffic video once, then run the pipeline
# (from anpr-backend)
python make_sample_traffic.py
python app\yolo_pipeline.py
```

Then open `dashboard/dashboard.html`.

### Video source options

Set these in `anpr-backend/.env` (see `anpr-backend/.env.example`):

```text
# Default: bundled traffic video file, no laptop camera needed
VIDEO_SOURCE=sample-traffic.mp4

# Or your own video / RTSP camera / webcam:
# VIDEO_SOURCE=C:\videos\traffic.mp4
# VIDEO_SOURCE=rtsp://camera-ip/stream
# VIDEO_SOURCE=0

CAMERA_ID=HYD01

# Local backend:
FASTAPI_URL=http://localhost:8000/api/detections
# Or send detections to the live dashboard backend:
# FASTAPI_URL=https://buildathon-backend-gjne.onrender.com/api/detections
```

## Tech stack

FastAPI, PostgreSQL, YOLOv8 (Ultralytics), EasyOCR, OpenCV,
Leaflet maps, Open-Meteo weather/air-quality APIs, Render hosting.
