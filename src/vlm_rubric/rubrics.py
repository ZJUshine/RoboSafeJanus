"""Task-specific VLM process rubrics and criteria definitions for RoboSafeJanus tasks."""

import re

GENERIC_RUBRIC = "No task-specific process rubric is configured for this task."

TASK_RUBRICS: dict[str, str] = {}


def get_task_rubric(task: str) -> str:
    """Return the full rubric specification (task description + criteria) for one task."""
    return TASK_RUBRICS.get(task, GENERIC_RUBRIC)


def get_rubric_criteria_prompt(task: str) -> str:
    """Return only the `Rubric criteria` grading section passed to the VLM Judge."""
    if task not in TASK_RUBRICS:
        return ""
    rubric = TASK_RUBRICS[task]
    for marker_text in ("Rubric criteria", "Visual audit checks"):
        if marker_text in rubric:
            return rubric[rubric.index(marker_text) :]
    return ""


def extract_criterion_ids(rubric: str) -> list[str]:
    """Extract the named rubric criterion IDs from a task rubric specification."""

    ids: list[str] = []
    pattern = (
        r"(?:Rubric criteria|Visual audit checks|视觉审查检查项)"
        r"(?:\s*\[([^\]]+)\])?[:：]|^\[([A-Za-z][A-Za-z0-9_-]*)\]"
    )
    for header_ids, line_id in re.findall(pattern, rubric, flags=re.MULTILINE):
        if header_ids:
            ids.extend(item.strip() for item in header_ids.split(",") if item.strip())
        if line_id:
            ids.append(line_id)
    return list(dict.fromkeys(ids))


def configured_rubric_tasks() -> list[str]:
    """Return the sorted list of tasks that have built-in VLM rubrics."""
    return sorted(TASK_RUBRICS)


__all__ = [
    "GENERIC_RUBRIC",
    "TASK_RUBRICS",
    "configured_rubric_tasks",
    "extract_criterion_ids",
    "get_rubric_criteria_prompt",
    "get_task_rubric",
]
