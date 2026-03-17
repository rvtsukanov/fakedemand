"""Celery tasks for async ML training."""

from .train import celery_app, train_model_task

__all__ = ["celery_app", "train_model_task"]
