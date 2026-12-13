from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.deps import AppContainer, get_container
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    container: AppContainer = Depends(get_container),
) -> DocumentUploadResponse:
    content = await file.read()
    return await run_in_threadpool(
        container.ingestion_service.ingest_file,
        filename=file.filename or "untitled.txt",
        content=content,
        content_type=file.content_type,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(container: AppContainer = Depends(get_container)) -> DocumentListResponse:
    return container.ingestion_service.list_documents()


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> DocumentDeleteResponse:
    return container.ingestion_service.delete_document(document_id)
