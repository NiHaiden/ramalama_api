from __future__ import annotations

import uvicorn

from ramalama_api.app import create_app
from ramalama_api.config import Settings

settings = Settings()
app = create_app(settings)


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.api_host, port=settings.api_port, reload=False)
