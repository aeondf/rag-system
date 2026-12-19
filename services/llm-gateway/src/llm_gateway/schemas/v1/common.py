from typing import Annotated

from pydantic import Field

ModelName = Annotated[
    str, Field(pattern=r"^[a-z0-9-]+/.+$", examples=["routerai/qwen/qwen3-embedding-8b"])
]
