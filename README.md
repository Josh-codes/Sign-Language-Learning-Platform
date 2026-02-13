# 🤟 Learn ASL — Sign Smart!

Real-time ASL alphabet practice app powered by a YOLO model and a simple Tkinter UI. The app shows a target sign, watches your webcam, and gives instant feedback as you match the sign. It includes a streak mechanic and lightweight gamification (score + levels) to keep practice fun.


## Features

- Live webcam preview with mirrored view
- YOLO-based detection running locally
- Target sign image and label for quick reference
- Streak goal (default 5) to confirm a correct sign
- Gamification: +10 points per completed sign, level up every 50 points
- Simple navigation: Previous / Next
- Works with common image formats, including optional AVIF support

## Demo
![Example screenshot](./img/demo2.gif)
![Example screenshot](./img/demo1.gif)

## Example Screenshot

![Example screenshot](./img/cap1.PNG)
![Example screenshot](./img/cap2.PNG)
![Example screenshot](./img/cap3.PNG)
![Example screenshot](./img/cap4.PNG)


## Project Structure

- `sign_language_trainer.py` — Desktop trainer app (Tkinter + YOLO)
- `my_model.pt` — YOLO model weights used by the trainer (copy your best model here)
- `sign_images/` — Reference images for each sign class (A.avif, B.png, etc.)
- `Train_YOLO_Models (5).ipynb` — Colab notebook to train a custom YOLO model
- `train/` — Example training outputs (args, results, weights)

## Requirements

- Python 3.10+ recommended
- Windows (tested). macOS/Linux should work with a compatible Python + Tkinter install.
- Packages:
  - ultralytics (YOLO)
  - opencv-python
  - numpy
  - Pillow
  - pillow-avif-plugin (only if you use `.avif` sign images)

Quick install using the provided requirements file:

```bash
# (Optional) Create and activate a virtual environment first
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Notes:
- Tkinter ships with most standard Python installs on Windows. If missing on Linux/macOS, install the OS package for Tk/Tcl.


## Getting Your Model and Images Ready

1. Model weights
   - Place your trained YOLO weights at the project root as `my_model.pt`.
   - If you trained using the provided notebook, copy `train/weights/best.pt` to `my_model.pt`.

2. Sign reference images (`sign_images/`)
   - Provide one image per class with the class name as the filename, e.g. `A.png`, `B.jpg` or `A.avif`.
   - Supported: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, and `.avif` (requires `pillow-avif-plugin`).

3. Class names
   - The app reads classes from the YOLO model (`model.names`).
   - It removes duplicates and orders them for display. Make sure you have a matching image for each class name.


## Run the Trainer

From the project root:

```bash
# Activate your environment (if not already)
.\.venv\Scripts\activate

# Launch the app
python sign_language_trainer.py
```

Controls and behavior:
- The app shows a target sign on the right.
- Hold up the matching sign to the camera; when the detector agrees consistently (default streak 5), you complete the sign.
- Score: +10 points per completion; Level: increases every 50 points.
- Use “Previous” and “Next” to navigate signs manually.

Configuration knobs (edit `sign_language_trainer.py` constants):
- `REQUIRED_STREAK = 5` — how many consecutive detections confirm success
- `MIN_CONFIDENCE = 0.5` — detection confidence threshold
- `SIGN_IMAGE_SIZE = (320, 320)` — size of the reference image canvas


## Train Your Own YOLO Model (Colab)

Use `Train_YOLO_Models (5).ipynb` to:
- Prepare a dataset (train/val split helper included)
- Install Ultralytics
- Auto-create a `data.yaml` from your `classes.txt`
- Train a detection model and export weights

After training:
- Copy `runs/detect/train/weights/best.pt` (or your preferred checkpoint) into this repo as `my_model.pt`.

I have used the colab notebook made by @EdjeElectronics 
Thankyou @EdjeElectronics for making such wonderful videos and notebooks on object detections!!!


## Troubleshooting

- "Model Missing" error on launch
  - Ensure `my_model.pt` exists at the project root.
  - File path must be correct; avoid special characters in the path.

- "Missing Sign Image" for a class
  - Add a reference image named exactly like the class (case-insensitive), e.g., `A.png` or `A.avif`.

- AVIF images don’t load
  - Install support: `pip install pillow pillow-avif-plugin`.

- Camera not accessible
  - Close other apps using the webcam.
  - On Windows, check privacy settings: Settings > Privacy > Camera.

- Low detection confidence / misses
  - Lower `MIN_CONFIDENCE` a bit (e.g., 0.4).
  - Improve lighting and background contrast.
  - Retrain with more/better-labeled data.


## Notes

- This app uses CPU by default. If you have a GPU and a compatible PyTorch/CUDA setup, Ultralytics can leverage it automatically.
- The UI is simple by design to keep focus on practice; feel free to tweak fonts, colors, and layout.


