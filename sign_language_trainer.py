import threading
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

from PIL import Image, ImageOps, ImageTk
from ultralytics import YOLO

try:  # noqa: SIM105
    import pillow_avif  # type: ignore # pylint: disable=import-error,unused-import
except ImportError:
    pillow_avif = None  # type: ignore


class SignLanguageTrainer:
    """
    Tkinter-based trainer application for practicing ASL alphabet signs using a YOLO model.
    """

    FRAME_INTERVAL_MS = 30
    REQUIRED_STREAK = 5
    MIN_CONFIDENCE = 0.5
    SIGN_IMAGE_SIZE = (320, 320)

    def __init__(self, model_path: Path, signs_dir: Path):
        self.model_path = model_path
        self.signs_dir = signs_dir

        self.root = tk.Tk()
        self.root.title("🤟 Learn ASL — Sign Smart!")
        self.root.geometry("1000x640")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._style_ui()
        self.model = self._load_model()

        self.class_names = self._get_sorted_class_names()
        self.sign_images = self._prepare_sign_images(self.class_names)

        self.current_index = 0
        self.correct_streak = 0
        self.is_running = False
        self.inference_lock = threading.Lock()

        self.cap: Optional[cv2.VideoCapture] = None

        self._build_layout()
        self._update_status("Initializing…")
        # self._update_target_display(progress_message="Streak: 0/5")
        self.start_camera()

    def _style_ui(self) -> None:
        self.root.configure(bg="#EAE6FF")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", font=("Poppins", 10), padding=6)
        style.configure("Status.TLabel", background="#A66CFF", foreground="#FFFFFF", font=("Poppins", 10))
        self.style = style

    def _load_model(self) -> YOLO:
        if not self.model_path.exists():
            messagebox.showerror("Model Missing", f"YOLO model file not found: {self.model_path}")
            raise SystemExit(1)

        try:
            return YOLO(str(self.model_path))
        except Exception as exc:  # pragma: no cover - safeguard for UI flow
            messagebox.showerror("Model Load Error", f"Failed to load YOLO model:\n{exc}")
            raise SystemExit(1) from exc

    def _get_sorted_class_names(self) -> List[str]:
        names_dict = self.model.names
        unique_names = sorted(set(names_dict.values()))
        # Prioritize alphabetical order if dataset corresponds to letters
        return sorted(unique_names, key=lambda item: (len(item), item))

    def _prepare_sign_images(self, class_names: List[str]) -> Dict[str, Path]:
        self.signs_dir.mkdir(parents=True, exist_ok=True)
        images: Dict[str, Path] = {}

        for label in class_names:
            existing = self._find_existing_image(label)
            if existing:
                images[label] = existing
            else:
                messagebox.showerror(
                    "Missing Sign Image",
                    f"No reference image found for sign '{label}'.\n"
                    f"Add an image named '{label}.png' (or .jpg/.jpeg/.webp/.bmp) to '{self.signs_dir}'.",
                )
                raise SystemExit(1)

        return images

    def _find_existing_image(self, label: str) -> Optional[Path]:
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"):
            candidate = self.signs_dir / f"{label}{ext}"
            if candidate.exists():
                return candidate
            candidate_upper = self.signs_dir / f"{label.upper()}{ext}"
            if candidate_upper.exists():
                return candidate_upper
        return None

    def _build_layout(self) -> None:
        # Top banner
        title_frame = tk.Frame(self.root, bg="#A66CFF", height=70)
        title_frame.pack(fill="x")

        title_label = tk.Label(
            title_frame,
            text="🤟 Learn ASL — Sign Smart!",
            font=("Poppins SemiBold", 22),
            bg="#A66CFF",
            fg="#FFFFFF",
        )
        title_label.pack(pady=12)

        # Main content area
        content = tk.Frame(self.root, bg="#EAE6FF")
        content.pack(fill="both", expand=True, padx=20, pady=20)

        # Camera area
        self.camera_frame = tk.Frame(content, bg="#FFFFFF", width=480, height=400, highlightthickness=0)
        self.camera_frame.pack(side="left", expand=True, fill="both", padx=10, pady=10)
        self.camera_frame.pack_propagate(False)

        self.video_label = tk.Label(self.camera_frame, bg="#FFFFFF")
        self.video_label.pack(fill="both", expand=True)

        # Sign reference area
        right_frame = tk.Frame(content, bg="#FFFFFF", width=480, height=400, highlightthickness=0)
        right_frame.pack(side="right", expand=True, fill="both", padx=10, pady=10)
        right_frame.pack_propagate(False)

        self.target_image_label = tk.Label(right_frame, bg="#FFFFFF")
        self.target_image_label.pack(expand=True, pady=(30, 10))

        self.target_text_label = tk.Label(
            right_frame,
            bg="#FFFFFF",
            fg="#3A2D54",
            font=("Poppins", 16, "bold"),
        )
        self.target_text_label.pack()

        self.progress_label = tk.Label(
            right_frame,
            bg="#FFFFFF",
            fg="#6F5AA6",
            font=("Poppins", 12),
        )
        self.progress_label.pack(pady=(8, 12))

        btn_frame = tk.Frame(right_frame, bg="#FFFFFF")
        btn_frame.pack(pady=(0, 18))

        self.prev_button = ttk.Button(btn_frame, text="⏮ Previous", command=self.previous_sign)
        self.next_button = ttk.Button(btn_frame, text="Next ⏭", command=self.skip_to_next_sign)
        self.prev_button.pack(side="left", padx=20)
        self.next_button.pack(side="right", padx=20)

        # Status bar
        self.status_var = tk.StringVar(value="Camera Active 🎥")
        self.status_label = ttk.Label(self.root, textvariable=self.status_var, style="Status.TLabel", anchor="center")
        self.status_label.pack(fill="x", side="bottom")

    def start_camera(self) -> None:
        if self.is_running:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Unable to access webcam.")
            self._update_status("Camera unavailable ⚠️")
            return

        self.is_running = True
        self._update_status("Camera Active 🎥")
        self._schedule_frame_update()

    def stop_camera(self) -> None:
        if not self.is_running:
            return

        self.is_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None
        self._update_status("Camera paused ⏸️")

    def reset_progress(self) -> None:
        self.current_index = 0
        self.correct_streak = 0
        # self._update_target_display(progress_message="Streak: 0/5")

    def _schedule_frame_update(self) -> None:
        if self.is_running:
            self.update_frame()
            self.root.after(self.FRAME_INTERVAL_MS, self._schedule_frame_update)

    def update_frame(self) -> None:
        if not self.cap or not self.cap.isOpened():
            self.stop_camera()
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return

        frame = cv2.flip(frame, 1)  # Mirror effect
        annotated_frame, detection_label = self._run_inference(frame)

        if detection_label:
            self._handle_detection(detection_label)

        image_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_tk = ImageTk.PhotoImage(image=image_pil)

        self.video_label.image = image_tk  # Keep reference
        self.video_label.configure(image=image_tk)

    def _run_inference(self, frame: np.ndarray) -> (np.ndarray, Optional[str]):
        detection_label = None

        with self.inference_lock:
            results = self.model.predict(
                source=frame,
                conf=self.MIN_CONFIDENCE,
                verbose=False,
                stream=False,
            )

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_idx = int(box.cls[0])
                label = self.model.names.get(cls_idx, "Unknown")
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                color = (128, 203, 196) if label == self.current_target else (255, 138, 101)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                caption = f"{label}: {conf:.2f}"
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                if label == self.current_target and conf >= self.MIN_CONFIDENCE:
                    detection_label = label

        return frame, detection_label

    def _handle_detection(self, detected_label: str) -> None:
        if detected_label == self.current_target:
            self.correct_streak += 1
            self.progress_label.config(text=f"Streak: {self.correct_streak}/{self.REQUIRED_STREAK}")
        else:
            self.correct_streak = 0
            self.progress_label.config(text="")

        if self.correct_streak >= self.REQUIRED_STREAK:
            self.correct_streak = 0
            self._advance_to_next_target(automatic=True)

    def skip_to_next_sign(self) -> None:
        self.correct_streak = 0
        self._advance_to_next_target(automatic=False, message="Skipped to next sign.")

    def previous_sign(self) -> None:
        self.correct_streak = 0
        self.current_index = (self.current_index - 1) % len(self.class_names)
        self._update_target_display(progress_message="Streak: 0/5 (revisit)")

    def _advance_to_next_target(self, automatic: bool, message: Optional[str] = None) -> None:
        self.current_index = (self.current_index + 1) % len(self.class_names)
        default_message = "Streak: 0/5"
        display_message = message if message else default_message
        self._update_target_display(progress_message=display_message)
        if message:
            self.progress_label.config(text=message)

    @property
    def current_target(self) -> str:
        return self.class_names[self.current_index]

    def _update_target_display(self, progress_message: Optional[str] = None) -> None:
        target_label = self.current_target
        target_path = self.sign_images[target_label]

        try:
            img = Image.open(target_path).convert("RGB")
        except Exception as exc:
            if pillow_avif is None and target_path.suffix.lower() == ".avif":
                message = (
                    f"Unable to load AVIF image for sign '{target_label}' at '{target_path}'.\n\n"
                    "Install AVIF support for Pillow:\n"
                    "    pip install pillow pillow-avif-plugin"
                )
            else:
                message = (
                    f"Unable to load image for sign '{target_label}' at '{target_path}'.\n\n{exc}"
                )

            messagebox.showerror("Image Load Error", message)
            raise SystemExit(1) from exc

        fitted = ImageOps.contain(img, self.SIGN_IMAGE_SIZE, Image.LANCZOS)
        canvas = Image.new("RGB", self.SIGN_IMAGE_SIZE, "#FFFFFF")
        offset = (
            (canvas.width - fitted.width) // 2,
            (canvas.height - fitted.height) // 2,
        )
        canvas.paste(fitted, offset)

        self.target_photo = ImageTk.PhotoImage(canvas)
        self.target_image_label.configure(image=self.target_photo)
        self.target_image_label.image = self.target_photo
        self.target_text_label.config(text=f"Make the sign for: {target_label.upper()}")
        if progress_message is None:
            self.progress_label.config(text="Streak: 0/5")
        else:
            self.progress_label.config(text=progress_message)

    def _update_status(self, message: str) -> None:
        if hasattr(self, "status_var"):
            self.status_var.set(message)
            self.status_label.update_idletasks()

    def on_close(self) -> None:
        self.stop_camera()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    model_file = base_dir / "my_model.pt"
    signs_directory = base_dir / "sign_images"

    app = SignLanguageTrainer(model_file, signs_directory)
    app.run()

