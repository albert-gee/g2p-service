# G2P Service

A containerized Grapheme-to-Phoneme (G2P) conversion service built with [SpeechBrain](https://speechbrain.github.io/)'s
[soundchoice-g2p](https://github.com/speechbrain/soundchoice-g2p) model.

The service can be run in two ways:

* **Docker** – for containerized deployment
* **Conda** – for local Python environment setup

The service requires **torchaudio v2.8.0** (not later) because SpeechBrain relies on the function
torchaudio.get_audio_backend, which was removed in later versions of torchaudio.

---

## Run with Docker

### Build the Docker image

```bash
docker build -t g2p-service .
```

### Configuration

| Environment Variable        | Default  | Description                                                               |
|:----------------------------|:---------|:--------------------------------------------------------------------------|
| `API_KEY`                   | `None`   | If set, requires `x-api-key` header for access. If unset, access is open. |
| `MAX_CONCURRENT_INFERENCES` | `2`      | Maximum parallel model inferences to prevent out-of-memory errors.        |
| `INFER_TIMEOUT_SECONDS`     | `30`     | Maximum duration (seconds) allowed for a single inference request.        |
| `MAX_TEXT_LENGTH`           | `4000`   | Maximum character length allowed for input text.                          |
| `MODEL_PATH`                | `(Auto)` | Internal container path where model files are stored.                     |

The service supports **Dev mode** (no API key required) and **Prod mode** (API key enforced).

---

### Dev Mode (No API Key)

Run the container:

```bash
docker run --rm -p 8000:8000 g2p-service
```

Test with `curl`:

```bash
curl -X POST "http://localhost:8000/phonemize" \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello world"}'
```

---

### Prod Mode (API Key Required)

Run the container:

```bash
docker run -d -p 8000:8000 -e API_KEY="secret-key" g2p-service
```

Test with `curl`:

```bash
curl -X POST "http://localhost:8000/phonemize" \
     -H "Content-Type: application/json" \
     -H "x-api-key: secret-key" \
     -d '{"text": "Secure text"}'
```

---

## Conda Usage

1. **Create and activate the environment**

```bash
conda create -n g2p-service python=3.10 -y
conda activate g2p-service
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Download the pretrained G2P model**

```bash
python src/download_model.py
```

4. **Run the FastAPI service**

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

5. **Test the API**

```bash
curl -X POST "http://127.0.0.1:8000/phonemize" \
     -H "Content-Type: application/json" \
     -d '{"text": "hello"}'
```

---

## API Endpoints

### 1. Health Check

**GET `/healthz`**
Check if the service is running.

**Response example:**

```json
{
  "status": "ok"
}
```

---

### 2. Readiness Check

**GET `/ready`**
Check if the model is loaded and service is ready to process requests.

**Response example (ready):**

```json
{
  "ready": true
}
```

**Response example (not ready / model not loaded):**

```json
{
  "detail": "Model not loaded"
}
```

---

### 3. Phonemize Text

**POST `/phonemize`**
Convert input text to phonemes. Requires API key if `API_KEY` is set.

**Request Headers (Prod mode):**

```http
x-api-key: <your-api-key>
Content-Type: application/json
```

**Request body:**

```json
{
  "text": "Hello world"
}
```

**Response body:**

```json
{
  "text": "Hello world",
  "phonemes": [
    "HH",
    "AH0",
    "L",
    "OW1",
    "W",
    "ER1",
    "L",
    "D"
  ]
}
```

**Errors:**

| HTTP Status | Cause                                 |
|-------------|---------------------------------------|
| 401         | Missing or invalid API key            |
| 503         | Service not ready or model not loaded |
| 504         | Inference timed out                   |
| 500         | Internal processing error             |

**Notes:**

* Input text is limited by `MAX_TEXT_LENGTH` (default 4000 characters).
* The service enforces a concurrency limit via `MAX_CONCURRENT_INFERENCES` to prevent out-of-memory errors.
* Inference is limited by `INFER_TIMEOUT_SECONDS` (default 30 seconds).
