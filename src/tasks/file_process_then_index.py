from celery import chain
from celery_app import celery_app, get_setup_utils
from helpers.config import get_settings
import asyncio
from tasks.file_processing import process_endpoint_task
from tasks.file_indexing import _indexing_endpoint_task

import logging
logger = logging.getLogger(__name__)

@celery_app.task(
                bind=True, name="tasks.file_process_then_index.push_after_process_task",
                autoretry_for=(Exception,),
                retry_kwargs={'max_retries': 3, 'countdown': 60}
                )
def push_after_process_task(self, prev_task_result):

    project_id = prev_task_result.get("project_id")
    file_id = prev_task_result.get("file_id")
    do_reset = prev_task_result.get("do_reset")

    task_results = asyncio.run(
        _indexing_endpoint_task(self, project_id, file_id, do_reset)
    )

    return {
        "project_id": project_id,
        "do_reset": do_reset,
        "task_results": task_results
    }


@celery_app.task(
                bind=True, name="tasks.process_workflow.process_and_push_workflow",
                autoretry_for=(Exception,),
                retry_kwargs={'max_retries': 3, 'countdown': 60}
                )
def process_and_push_workflow(self, project_id,
            file_id, pdf_handling_strategy, chunking_strategy,
            base_strategy, chunk_size,             
            overlap_size, hierarchy_sizes, do_reset):

    workflow = chain(
        process_endpoint_task.s(project_id, file_id, pdf_handling_strategy, chunking_strategy,
                    base_strategy, chunk_size, overlap_size, hierarchy_sizes, do_reset),
        push_after_process_task.s()
    )

    result = workflow.apply_async()

    return {
        "signal": "WORKFLOW_STARTED",
        "workflow_id": result.id,
        "tasks": ["tasks.file_processing.process_endpoint_task", 
                "tasks.file_indexing.indexing_endpoint_task"]
    }
