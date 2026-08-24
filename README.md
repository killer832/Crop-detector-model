# Crop Disease Detector API

## Run locally

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app:app --host 0.0.0.0 --port 8000
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Predict from an image

Send a multipart `POST` request to `/predict`. The form field must be named
`image`.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "image=@leaf.jpg;type=image/jpeg"
```

Example response:

```json
{"prediction":"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot","confidence":96.08}
```

## Deploy to Render

1. Push this project to a GitHub repository.
2. In Render, create a Blueprint from that repository. Render reads
   `render.yaml` and installs the packages in `requirements.txt`.
3. Set these optional environment variables in the Render service settings:
   - `API_KEY`: protects `/predict`; clients then send it as `X-API-Key`.
   - `ALLOWED_ORIGINS`: comma-separated frontend origins, such as
     `https://example.com`. It defaults to `*`.
   - `MAX_UPLOAD_BYTES`: maximum request image size, default `10485760` (10 MiB).
   - `MAX_CONCURRENT_INFERENCES`: in-process inference limit, default `2`.

For a public production API, set `API_KEY` and restrict `ALLOWED_ORIGINS`.
Scale using additional Render instances rather than adding Uvicorn workers:
each worker loads a separate copy of the PyTorch model.
