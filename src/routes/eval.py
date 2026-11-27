import logging
from typing import Literal, Optional

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from controllers import RAGController, EvalController, EvalError
from helpers import get_settings
from models.enums import ResponseSignal
from utils.eval_report import build_report, report_markdown, comparison_table

logger = logging.getLogger("uvicorn.error")

eval_router = APIRouter(
    prefix="/api/v1/eval",
    tags=["evaluation"],
)

class EvalRequest(BaseModel):
    file_id: str                                   # the asset name returned by /data
    num_questions: int = Field(20, ge=4, le=50)
    top_k: int = Field(5, ge=1, le=20)
    testset_run_id: Optional[str] = None           # reuse the questions of an earlier run


def _error(code: int, detail: str, signal: str = None):
    content = {"detail": detail}
    if signal:
        content["signal"] = signal
    return JSONResponse(status_code=code, content=content)


@eval_router.post("/run/{project_id}")
async def run_evaluation(request: Request, project_id: str, body: EvalRequest,
                        format: Literal["json", "markdown"] = "json"):
    app, s = request.app, get_settings()
    print("================")
    if getattr(app, "EvalRunModel", None) is None:
        return _error(501, "Evaluation requires DB_PROVIDER=POSTGRESQL")
    if app.eval_llm_client is None:
        return _error(400, "Set EVAL_LLM_MODEL_ID: the evaluation LLM is not configured")
    if body.num_questions > s.EVAL_MAX_QUESTIONS:
        return _error(400, f"num_questions is limited to {s.EVAL_MAX_QUESTIONS}")
    print("================")

    project_model = await app.ProjectModel.create_instance(db_client=app.db_client)
    project = await project_model.get_project(project_id=project_id)
    if project is None:
        return _error(404, "project not found", ResponseSignal.PROJECT_NOT_FOUND_ERROR.value)
    print("================")

    asset_model = await app.AssetModel.create_instance(db_client=app.db_client)
    asset = await asset_model.get_asset_record_by_id_and_name(
        asset_project_id=project.project_id, asset_name=body.file_id)
    if asset is None:
        return _error(404, "file not found in this project", ResponseSignal.FILE_ID_ERROR.value)
    print("================")

    chunk_model = await app.DataChunkModel.create_instance(db_client=app.db_client)
    run_model = await app.EvalRunModel.create_instance(db_client=app.db_client)
    print("================")

    controller = EvalController(
        rag_controller=RAGController(
            vectordb_client=app.vectordb_client, generation_client=app.generation_client,
            embedding_client=app.embedding_client, template_parser=app.template_parser),
        llm_client=app.eval_llm_client,
        embedding_client=app.embedding_client,
        chunk_model=chunk_model,
        run_model=run_model,
        template_parser=app.template_parser,
        eval_run_cls=app.EvalRun,
    )
    print("================")

    try:
        print("================")

        run = await controller.run(project=project, asset=asset,
                                num_questions=body.num_questions, top_k=body.top_k,
                                testset_run_id=body.testset_run_id)
    except EvalError as e:
        return _error(400, str(e))
    except Exception:
        logger.exception("Evaluation failed")
        return _error(500, "Evaluation failed, see the server log")
    print("================")


    report = build_report(run)
    if format == "markdown":
        return PlainTextResponse(report_markdown(report), media_type="text/markdown")
    return JSONResponse(content=report)


@eval_router.get("/runs/{project_id}")
async def list_runs(request: Request, project_id: str, file_id: Optional[str] = None,
                    limit: int = 20):
    """All runs of a project (or one file), newest first, as a comparison table.
    Re-run the same file with different chunking strategies to compare them."""
    if getattr(request.app, "EvalRunModel", None) is None:
        return _error(501, "Evaluation requires DB_PROVIDER=POSTGRESQL")
    run_model = await request.app.EvalRunModel.create_instance(db_client=request.app.db_client)
    runs = await run_model.list_runs(project_id, file_id, min(limit, 100))
    return {
        "comparison_table": comparison_table(runs),
        "runs": [{"run_id": str(r.run_uuid), "file_id": r.eval_asset_name,
                "chunking_strategy": r.chunking_strategy, "summary": r.summary}
                for r in runs],
    }


@eval_router.get("/run/{run_id}")
async def get_run(request: Request, run_id: str, format: Literal["json", "markdown"] = "json"):
    if getattr(request.app, "EvalRunModel", None) is None:
        return _error(501, "Evaluation requires DB_PROVIDER=POSTGRESQL")
    run_model = await request.app.EvalRunModel.create_instance(db_client=request.app.db_client)
    run = await run_model.get_run_by_uuid(run_id)
    if run is None:
        return _error(404, "run not found")
    report = build_report(run)
    if format == "markdown":
        return PlainTextResponse(report_markdown(report), media_type="text/markdown")
    return JSONResponse(content=report)