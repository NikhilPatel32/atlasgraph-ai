from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.services.document_parser import DocumentParseError
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/api/documents", tags=["Documents"])

MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


@router.post("/upload")
def upload_document(request: Request, file: UploadFile = File(...)):

    filename = (file.filename or "unknown").replace("\\", "/").rsplit("/", 1)[-1]

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415, detail="Only PDF, TXT and Markdown are supported"
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Maximum file size is 5 MB")

    if not content:
        raise HTTPException(status_code=400, detail="File is empty")

    service: IngestionService = request.app.state.ingestion_service

    try:
        return service.ingest(filename=filename, content=content)

    except DocumentParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("")
def list_documents(request: Request):

    service: IngestionService = request.app.state.ingestion_service

    documents = service.list_documents()

    return {"count": len(documents), "documents": documents}
