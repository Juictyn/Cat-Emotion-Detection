"""Serve the local eMEOWtion image classifier."""

import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.nn import functional as F
from transformers import CLIPModel

from scripts.train_clip import ImageAdapter, clip_preprocess
from utils import get_device

WEB = Path(__file__).resolve().parents[1] / "web"
MAX_UPLOAD = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 24_000_000
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/sample.jpg": ("sample.jpg", "image/jpeg"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("results/clip/eMEOWtion2_retrain/clip_guideline_strong_seed42.pth"))
    parser.add_argument("--model", help="Pretrained CLIP ID or local model directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    # Reload public pretrained weights when the original local cache no longer exists.
    model_id = args.model or checkpoint["model_id"]
    if Path(model_id).is_absolute() and not Path(model_id).exists():
        model_id = "openai/clip-vit-base-patch32"
    encoder = CLIPModel.from_pretrained(model_id).to(device).eval()
    state = checkpoint["adapter_state_dict"]
    adapter = ImageAdapter(state["prototypes"], state["logit_scale"]).to(device).eval()
    adapter.load_state_dict(state)
    classes = checkpoint["class_names"]
    recipes = checkpoint["descriptions"]
    preprocess = clip_preprocess()

    class Handler(BaseHTTPRequestHandler):
        def send_payload(self, status, content_type, payload):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, data):
            self.send_payload(status, "application/json; charset=utf-8",
                              json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):
            entry = ASSETS.get(self.path)
            if entry is None:
                self.send_error(404)
                return
            name, content_type = entry
            self.send_payload(200, content_type, (WEB / name).read_bytes())

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_UPLOAD:
                self.send_json(413, {"error": "Choose an image that is 10 MB or smaller."})
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(size))) as source:
                    if source.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("Unsupported format")
                    if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                        raise Image.DecompressionBombError("Image exceeds pixel limit")
                    pixels = preprocess(ImageOps.exif_transpose(source).convert("RGB"))
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                self.send_json(400, {"error": "Could not read this image. Choose a JPG, PNG, or WebP file."})
                return

            with torch.inference_mode():
                pooled = encoder.vision_model(pixel_values=pixels.unsqueeze(0).to(device)).pooler_output
                vector = F.normalize(encoder.visual_projection(pooled), dim=-1)
                scores = adapter(vector).softmax(dim=-1)[0].cpu().tolist()
            predictions = sorted(zip(classes, scores, recipes), key=lambda item: item[1], reverse=True)
            self.send_json(200, {"predictions": [
                {"label": label, "score": score, "description": description}
                for label, score, description in predictions
            ]})

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Local: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
