import json

from fastapi import FastAPI, Request

app = FastAPI()
LAST: dict = {}


@app.post("/callback")
async def callback(request: Request) -> dict[str, bool]:
    payload = await request.json()
    LAST.clear()
    LAST.update(payload)
    print(json.dumps(payload), flush=True)
    return {"ok": True}


@app.get("/last")
def last() -> dict:
    return LAST


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
