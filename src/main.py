from fastapi import FastAPI

app = FastAPI(title="OrderFlow Atlas", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "engine_version": "not-loaded"}
