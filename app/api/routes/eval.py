from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppContainer, get_container
from app.schemas.eval import EvalReport

router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.post("/run", response_model=EvalReport)
async def run_evaluation(container: AppContainer = Depends(get_container)) -> EvalReport:
    return await container.eval_runner.run()
