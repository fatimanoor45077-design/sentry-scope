# SentryScope

An Agentic Visual Compliance Assistant for Lab & Workshop Safety.

## CV alert JSON

The computer-vision module writes a JSON array to `alerts/events.json`, ready
for the Flask/AI layer to read. Each alert has `event`, `person_id`,
`confidence`, `camera`, `timestamp`, and `source_type`; video/webcam alerts
also include `duration`. Image alerts include the input image filename and all
violations assigned to that person.

Run image detection:

```powershell
python -m cv_module.test_image
```

Run a video file:

```powershell
python -m cv_module.ppe_tracker --source path/to/video.mp4
```

Run the webcam (press `q` to quit):

```powershell
python -m cv_module.ppe_tracker --source 0 --show
```

Run an RTSP IP-camera stream:

```powershell
python -m cv_module.ppe_tracker --source "rtsp://username:password@192.168.1.50:554/stream" --show
```

Replace the URL with the RTSP URL supplied by the camera. A normal USB laptop
webcam does not provide an RTSP URL; it uses `--source 0` unless a separate
streaming application exposes it over RTSP.

Video/webcam alerts are immediate by default. Use `--min-duration 10` when
you want an alert only after a violation has been continuously visible for 10
seconds.

Project by:
- Noor Fatima(RAG & Agent)
- Sameen Shazad (Computer Vision)S
