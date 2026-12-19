
from fastapi import FastAPI, File, UploadFile, HTTPException
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from io import BytesIO

app = FastAPI(
    title="Intel Image Classification API",
    description="AI-powered Natural Scene Recognition API",
    version="1.0"
)

CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "intel_mobilenet_savedmodel"
)

model = tf.saved_model.load(str(MODEL_PATH))
infer = model.signatures["serving_default"]


@app.get("/")
def home():
    return {
        "message": "Intel Image Classification API is running!"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    try:
        contents = await file.read()

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        outputs = infer(
            input_layer_4=tf.convert_to_tensor(image_array)
        )

        predictions = outputs["output_0"].numpy()[0]

        probabilities = predictions / np.sum(predictions)

        predicted_index = int(np.argmax(probabilities))

        return {
            "filename": file.filename,
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(
                float(probabilities[predicted_index]) * 100,
                2
            ),
            "all_probabilities": {
                name: round(float(prob) * 100, 2)
                for name, prob in zip(CLASS_NAMES, probabilities)
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image processing failed: {str(e)}"
        )
