from __future__ import annotations

from fastapi import APIRouter, Response

from app.schemas.export import ExportRequest
from app.services.exporter import export_response

router = APIRouter(prefix="/export", tags=["export"])


@router.post("")
def export_assistant_response(payload: ExportRequest) -> Response:
    content, media_type, filename = export_response(payload)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
