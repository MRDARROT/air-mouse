# Air Mouse

Control your Windows cursor with hand tracking via your webcam.

## Install & Play (Windows)

1. Go to [Releases](https://github.com/MRDARROT/air-mouse/releases).
2. Download **`AirMouse-Setup.exe`**.
3. Run it and open **Air Mouse** from your Desktop or Start Menu.
   - *SmartScreen prompt:* Click **More info** -> **Run anyway** (the installer isn't code-signed).

No Python, Git, or setup required.

## For Developers (Source & Build)

- Source: `air_mouse.py` (or `src/air_mouse.py`), `assets/hand_landmarker.task`, `requirements.txt`
- Build: PyInstaller (`--collect-all mediapipe`) -> Inno Setup (`AirMouse-Setup.exe`)
