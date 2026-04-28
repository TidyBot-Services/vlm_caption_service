"""Entry point: python -m vlm_caption_server"""

import uvicorn

from . import config


def main() -> None:
    uvicorn.run(
        "vlm_caption_server.server:app",
        host=config.HOST,
        port=config.PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
