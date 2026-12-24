"""Tkinter front end for the brain-tumour image classifier.

Model artifacts default to ./final_model beside this file. Set
BRAIN_TUMOR_MODEL_PATH to override that location (absolute or app-relative).
"""

import os
from pathlib import Path
from typing import Callable, Any

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH_ENV = "BRAIN_TUMOR_MODEL_PATH"
DEFAULT_MODEL_PATH = APP_DIR / "final_model"


def resolve_model_path(model_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve an explicit, environment-provided, or repository-local model path."""
    configured = model_path if model_path is not None else os.environ.get(MODEL_PATH_ENV)
    candidate = Path(configured).expanduser() if configured else DEFAULT_MODEL_PATH
    if not candidate.is_absolute():
        candidate = APP_DIR / candidate
    return candidate.resolve()


def load_classifier_model(
    model_path: str | os.PathLike[str] | None = None,
    loader: Callable[[str], Any] | None = None,
) -> Any:
    """Load model artifacts, reporting a useful error when they are unavailable."""
    path = resolve_model_path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifacts were not found at '{path}'. Place the trained model "
            f"in '{DEFAULT_MODEL_PATH}' or set {MODEL_PATH_ENV} to its location."
        )
    if loader is None:
        from tensorflow import keras

        loader = keras.models.load_model
    return loader(str(path))


def main() -> None:
    """Build and run the desktop classifier UI."""
    import numpy as np
    from tensorflow import keras
    from keras.preprocessing.image import ImageDataGenerator
    from keras.utils import img_to_array, load_img
    from tkinter import Tk, Label, Button, filedialog, messagebox

    try:
        model = load_classifier_model()
    except (FileNotFoundError, ImportError, OSError) as exc:
        messagebox.showerror("Model unavailable", str(exc))
        return

    root = Tk()
    root.title("Brain Tumor Classification")
    result_label = Label(root, text="Select an MRI image to classify.", font=("Helvetica", 12))
    result_label.pack(padx=12, pady=12)

    def classify_image() -> None:
        file_path = filedialog.askopenfilename()
        if not file_path:
            return
        try:
            image = load_img(file_path, target_size=(224, 224))
            image_array = img_to_array(image)
            image_batch = np.expand_dims(image_array, axis=0)
            datagen = ImageDataGenerator(
                rescale=1.0 / 255,
                preprocessing_function=keras.applications.vgg16.preprocess_input,
            )
            prediction = model.predict(datagen.flow(x=image_batch))
            predicted_class = int(np.argmax(prediction, axis=1)[0])
            labels = {
                0: "This tumor appears to be a glioma.",
                1: "This tumor appears to be a meningioma.",
                2: "There does not appear to be a tumor present.",
                3: "This tumor appears to be an other tumor type.",
            }
            result_label.config(
                text=labels.get(predicted_class, "This tumor appears to be a pituitary tumor.")
            )
        except Exception as exc:
            result_label.config(text=f"Unable to classify image: {exc}")

    Button(root, text="Select MRI image", command=classify_image).pack(padx=12, pady=8)
    root.mainloop()


if __name__ == "__main__":
    main()
