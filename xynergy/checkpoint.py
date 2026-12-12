"""Download the fixed-mask regression checkpoint for a hosted Xynergy app."""

import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

FIXED_TABICL_SHA256 = "9d8d6f06fc598632e6bcec5b4edf214b9bc90e72b2d24a2fe1b928ec6ebb211a"
FIXED_TABICL_SIZE = 114_298_032
DEFAULT_TABICL_CHECKPOINT_URL = (
    "https://github.com/kazilab/xynergy/releases/download/v0.0.9/tabicl-xynergy.ckpt"
)


def download_fixed_tabicl_checkpoint(url: str, checkpoint: Path) -> None:
    """Write the verified benchmark checkpoint from a server-configured HTTPS URL."""
    digest = hashlib.sha256()
    size = 0
    try:
        if urlsplit(url).scheme != "https":
            raise ValueError("The server's TabICLv2 checkpoint URL must use HTTPS.")
        with urlopen(url, timeout=30) as response, checkpoint.open("xb") as target:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("The server's TabICLv2 checkpoint must be served over HTTPS.")
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > FIXED_TABICL_SIZE:
                    raise ValueError("The download differs from Xynergy's fixed TabICLv2 checkpoint.")
                target.write(chunk)
                digest.update(chunk)
        if size != FIXED_TABICL_SIZE or digest.hexdigest() != FIXED_TABICL_SHA256:
            raise ValueError("The download differs from Xynergy's fixed TabICLv2 checkpoint.")
    except (OSError, HTTPException) as error:
        raise ValueError("The app could not download its TabICLv2 checkpoint. Please try again later.") from error
