import base64
import json
import math
import mimetypes
import os
import time
import traceback
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import fitz
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


POSITIVE_PROMPT = (
    "Archviz, photographic, photorealistic render, 8k, professional interior "
    "design architecture photography, soft studio lighting, high textures detail"
)

CATALOG_PDF_PATH = os.environ.get("CATALOG_PDF_PATH", "/var/task/catalog/catalog.pdf")
CACHE_DIR = Path(os.environ.get("CATALOG_CACHE_DIR", "/tmp/catalog_embeddings"))
CLIP_MODEL_NAME = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
AI_PROVIDER = os.environ.get("AI_PROVIDER", "fal").lower()

_clip_model: Optional[CLIPModel] = None
_clip_processor: Optional[CLIPProcessor] = None
_catalog_index: Optional[List[Dict[str, Any]]] = None


class ApiError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def load_clip() -> Tuple[CLIPModel, CLIPProcessor]:
    global _clip_model, _clip_processor

    if _clip_model is None or _clip_processor is None:
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        _clip_model.eval()

    return _clip_model, _clip_processor


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def image_to_embedding(image: Image.Image) -> np.ndarray:
    model, processor = load_clip()
    rgb_image = image.convert("RGB")
    inputs = processor(images=rgb_image, return_tensors="pt")

    with torch.no_grad():
        features = model.get_image_features(**inputs)

    embedding = features[0].cpu().numpy().astype(np.float32)
    return normalize_embedding(embedding)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def extract_catalog_images(pdf_path: str, output_dir: Path) -> List[Dict[str, Any]]:
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise ApiError(
            f"Catalog PDF not found at {pdf_file}. Configure CATALOG_PDF_PATH.",
            status_code=500,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    document = fitz.open(str(pdf_file))
    extracted: List[Dict[str, Any]] = []

    for page_index in range(len(document)):
        page = document[page_index]
        page_images = page.get_images(full=True)

        if not page_images:
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image_path = output_dir / f"page_{page_index + 1:03d}_render.png"
            pixmap.save(str(image_path))
            extracted.append(
                {
                    "page": page_index + 1,
                    "image_index": 0,
                    "path": str(image_path),
                    "source": "page_render",
                }
            )
            continue

        for image_index, image_info in enumerate(page_images, start=1):
            xref = image_info[0]
            base_image = document.extract_image(xref)
            extension = base_image.get("ext", "png")
            image_bytes = base_image["image"]
            image_path = output_dir / (
                f"page_{page_index + 1:03d}_image_{image_index:02d}.{extension}"
            )

            image_path.write_bytes(image_bytes)
            extracted.append(
                {
                    "page": page_index + 1,
                    "image_index": image_index,
                    "path": str(image_path),
                    "source": "embedded_image",
                }
            )

    document.close()
    return extracted


def prepare_catalog_embeddings(force_rebuild: bool = False) -> List[Dict[str, Any]]:
    global _catalog_index

    if _catalog_index is not None and not force_rebuild:
        return _catalog_index

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    index_path = CACHE_DIR / "catalog_index.json"
    embeddings_path = CACHE_DIR / "catalog_embeddings.npy"

    if index_path.exists() and embeddings_path.exists() and not force_rebuild:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        embeddings = np.load(str(embeddings_path))
        _catalog_index = [
            {**item, "embedding": embeddings[position]}
            for position, item in enumerate(metadata)
        ]
        return _catalog_index

    image_dir = CACHE_DIR / "images"
    catalog_images = extract_catalog_images(CATALOG_PDF_PATH, image_dir)
    if not catalog_images:
        raise ApiError("No images were extracted from the catalog PDF.", 500)

    prepared_items: List[Dict[str, Any]] = []
    embeddings: List[np.ndarray] = []

    for item in catalog_images:
        try:
            with Image.open(item["path"]) as source_image:
                embedding = image_to_embedding(source_image)
        except Exception:
            continue

        prepared_items.append(item)
        embeddings.append(embedding)

    if not prepared_items:
        raise ApiError("Catalog images could not be embedded.", 500)

    embedding_array = np.vstack(embeddings).astype(np.float32)
    serializable_index = [
        {key: value for key, value in item.items() if key != "embedding"}
        for item in prepared_items
    ]

    index_path.write_text(json.dumps(serializable_index), encoding="utf-8")
    np.save(str(embeddings_path), embedding_array)

    _catalog_index = [
        {**item, "embedding": embedding_array[position]}
        for position, item in enumerate(serializable_index)
    ]
    return _catalog_index


def crop_floor_region(image: Image.Image) -> Image.Image:
    width, height = image.size
    left = math.floor(width * 0.08)
    top = math.floor(height * 0.55)
    right = math.ceil(width * 0.92)
    bottom = height
    return image.crop((left, top, right, bottom))


def find_best_texture(sketchup_image: Image.Image) -> Dict[str, Any]:
    floor_region = crop_floor_region(sketchup_image)
    query_embedding = image_to_embedding(floor_region)
    catalog_index = prepare_catalog_embeddings()

    best_match: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for item in catalog_index:
        score = cosine_similarity(query_embedding, item["embedding"])
        if score > best_score:
            best_score = score
            best_match = item

    if best_match is None:
        raise ApiError("No matching texture found in the catalog.", 500)

    return {
        **{key: value for key, value in best_match.items() if key != "embedding"},
        "similarity": best_score,
    }


def file_to_data_uri(path: str, mime_type: Optional[str] = None) -> str:
    inferred_mime = mime_type or mimetypes.guess_type(path)[0] or "image/png"
    encoded = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
    return f"data:{inferred_mime};base64,{encoded}"


def bytes_to_data_uri(file_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(file_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    request = Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise ApiError(f"AI provider returned {error.code}: {body}", 502)
    except URLError as error:
        raise ApiError(f"Could not reach AI provider: {error.reason}", 502)


def get_json(url: str, headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    request = Request(url=url, headers=headers, method="GET")

    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise ApiError(f"AI provider polling failed {error.code}: {body}", 502)
    except URLError as error:
        raise ApiError(f"Could not poll AI provider: {error.reason}", 502)


def extract_render_url(provider_response: Dict[str, Any]) -> str:
    candidates = [
        provider_response.get("renderUrl"),
        provider_response.get("image"),
        provider_response.get("output"),
    ]

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.startswith("http"):
            return candidate
        if isinstance(candidate, list) and candidate:
            first = candidate[0]
            if isinstance(first, str) and first.startswith("http"):
                return first
            if isinstance(first, dict) and isinstance(first.get("url"), str):
                return first["url"]
        if isinstance(candidate, dict) and isinstance(candidate.get("url"), str):
            return candidate["url"]

    images = provider_response.get("images")
    if isinstance(images, list) and images:
        first_image = images[0]
        if isinstance(first_image, dict) and isinstance(first_image.get("url"), str):
            return first_image["url"]

    raise ApiError("AI provider response did not contain a render URL.", 502)


def call_fal(sketchup_data_uri: str, texture_data_uri: str) -> str:
    api_key = os.environ.get("FAL_API_KEY")
    model_endpoint = os.environ.get("FAL_MODEL_ENDPOINT")

    if not api_key or not model_endpoint:
        raise ApiError("Missing FAL_API_KEY or FAL_MODEL_ENDPOINT.", 500)

    payload = {
        "prompt": POSITIVE_PROMPT,
        "image_url": sketchup_data_uri,
        "ip_adapter_image_url": texture_data_uri,
        "reference_image_url": texture_data_uri,
    }
    headers = {"Authorization": f"Key {api_key}"}
    timeout = int(os.environ.get("AI_REQUEST_TIMEOUT", "60"))

    response = post_json(
        f"https://queue.fal.run/{model_endpoint}",
        payload,
        headers,
        timeout,
    )

    status_url = response.get("status_url")
    response_url = response.get("response_url")

    if not status_url or not response_url:
        return extract_render_url(response)

    for _ in range(int(os.environ.get("AI_POLL_ATTEMPTS", "30"))):
        status = get_json(status_url, headers, timeout)
        if status.get("status") == "COMPLETED":
            final_response = get_json(response_url, headers, timeout)
            return extract_render_url(final_response)
        if status.get("status") in {"FAILED", "CANCELLED"}:
            raise ApiError(f"Fal.ai job failed: {status}", 502)
        time.sleep(float(os.environ.get("AI_POLL_INTERVAL", "2")))

    raise ApiError("Fal.ai job timed out.", 504)


def call_replicate(sketchup_data_uri: str, texture_data_uri: str) -> str:
    api_token = os.environ.get("REPLICATE_API_TOKEN")
    version = os.environ.get("REPLICATE_VERSION")

    if not api_token or not version:
        raise ApiError("Missing REPLICATE_API_TOKEN or REPLICATE_VERSION.", 500)

    headers = {
        "Authorization": f"Token {api_token}",
        "Prefer": "wait",
    }
    payload = {
        "version": version,
        "input": {
            "prompt": POSITIVE_PROMPT,
            "image": sketchup_data_uri,
            "ip_adapter_image": texture_data_uri,
            "reference_image": texture_data_uri,
        },
    }
    timeout = int(os.environ.get("AI_REQUEST_TIMEOUT", "120"))

    response = post_json(
        "https://api.replicate.com/v1/predictions",
        payload,
        headers,
        timeout,
    )

    if response.get("status") == "failed":
        raise ApiError(f"Replicate prediction failed: {response.get('error')}", 502)

    return extract_render_url(response)


def call_ai_provider(sketchup_bytes: bytes, sketchup_mime: str, texture_path: str) -> str:
    sketchup_data_uri = bytes_to_data_uri(sketchup_bytes, sketchup_mime)
    texture_data_uri = file_to_data_uri(texture_path)

    if AI_PROVIDER == "replicate":
        return call_replicate(sketchup_data_uri, texture_data_uri)
    if AI_PROVIDER == "fal":
        return call_fal(sketchup_data_uri, texture_data_uri)

    raise ApiError(f"Unsupported AI_PROVIDER: {AI_PROVIDER}", 500)


def parse_multipart_image(headers: Any, body: bytes) -> Tuple[bytes, str, str]:
    content_type = headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ApiError("Request must be multipart/form-data with an image field.")

    parser_input = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        + body
    )
    message = BytesParser(policy=policy.default).parsebytes(parser_input)

    for part in message.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if field_name != "image":
            continue

        file_bytes = part.get_payload(decode=True)
        filename = part.get_filename() or "upload.png"
        mime_type = part.get_content_type() or "image/png"

        if not file_bytes:
            raise ApiError("Uploaded image is empty.")
        if not mime_type.startswith("image/"):
            raise ApiError("Uploaded file must be an image.")

        return file_bytes, mime_type, filename

    raise ApiError("Image field not found in multipart request.")


def process_render_request(headers: Any, body: bytes) -> Dict[str, Any]:
    image_bytes, mime_type, filename = parse_multipart_image(headers, body)

    with NamedTemporaryFile(suffix=Path(filename).suffix or ".png", delete=False) as temp:
        temp.write(image_bytes)
        temp_path = temp.name

    try:
        with Image.open(temp_path) as sketchup_image:
            best_texture = find_best_texture(sketchup_image)

        render_url = call_ai_provider(
            sketchup_bytes=image_bytes,
            sketchup_mime=mime_type,
            texture_path=best_texture["path"],
        )

        return {
            "success": True,
            "renderUrl": render_url,
            "matchedTexture": {
                "page": best_texture["page"],
                "imageIndex": best_texture["image_index"],
                "path": best_texture["path"],
                "similarity": best_texture["similarity"],
            },
        }
    finally:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except Exception:
            pass


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_POST(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ApiError("Request body is empty.")

            body = self.rfile.read(content_length)
            response = process_render_request(self.headers, body)
            self.send_json(response, 200)
        except ApiError as error:
            self.send_json({"success": False, "error": str(error)}, error.status_code)
        except Exception as error:
            if os.environ.get("DEBUG_API_ERRORS") == "1":
                detail = traceback.format_exc()
            else:
                detail = str(error)
            self.send_json({"success": False, "error": detail}, 500)

    def do_GET(self) -> None:
        self.send_json(
            {
                "success": True,
                "message": "Render API is online. Send a POST request with multipart field 'image'.",
            },
            200,
        )

    def send_cors_headers(self) -> None:
        allowed_origin = os.environ.get("ALLOWED_ORIGIN", "*")
        self.send_header("Access-Control-Allow-Origin", allowed_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def send_json(self, payload: Dict[str, Any], status_code: int) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)
