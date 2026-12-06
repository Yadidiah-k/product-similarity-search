from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from similarity.config import Settings, get_settings


@dataclass
class StepRecord:
    name: str
    rows_before: int
    rows_after: int
    columns_after: int
    seconds: float


@dataclass
class PipelineState:
    table: pd.DataFrame
    metrics: dict[str, float] = field(default_factory=dict)
    history: list[StepRecord] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)


StepFunction = Callable[[PipelineState, Settings], PipelineState]
TableFunction = Callable[[pd.DataFrame, Settings], pd.DataFrame]


@dataclass(frozen=True)
class PipelineStep:
    name: str
    function: StepFunction
    required_columns: tuple[str, ...] = ()


def build_table_step(name: str, table_function: TableFunction, required_columns: tuple[str, ...] = ()) -> PipelineStep:
    def run_table_step(state: PipelineState, settings: Settings) -> PipelineState:
        state.table = table_function(state.table, settings)
        return state

    return PipelineStep(name, run_table_step, required_columns)


class Pipeline:
    def __init__(self, steps: list[PipelineStep] | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.steps: list[PipelineStep] = []
        for step in steps or []:
            self.add_step(step)

    @property
    def step_names(self) -> list[str]:
        return [step.name for step in self.steps]

    def position_of(self, name: str) -> int:
        if name not in self.step_names:
            raise KeyError(f"No step named '{name}'. Steps: {self.step_names}")
        return self.step_names.index(name)

    def add_step(self, step: PipelineStep) -> Pipeline:
        if step.name in self.step_names:
            raise ValueError(f"A step named '{step.name}' already exists")
        self.steps.append(step)
        return self

    def insert_step_after(self, existing_name: str, step: PipelineStep) -> Pipeline:
        if step.name in self.step_names:
            raise ValueError(f"A step named '{step.name}' already exists")
        self.steps.insert(self.position_of(existing_name) + 1, step)
        return self

    def insert_step_before(self, existing_name: str, step: PipelineStep) -> Pipeline:
        if step.name in self.step_names:
            raise ValueError(f"A step named '{step.name}' already exists")
        self.steps.insert(self.position_of(existing_name), step)
        return self

    def replace_step(self, existing_name: str, step: PipelineStep) -> Pipeline:
        self.steps[self.position_of(existing_name)] = step
        return self

    def remove_step(self, existing_name: str) -> Pipeline:
        del self.steps[self.position_of(existing_name)]
        return self

    def copy(self) -> Pipeline:
        return Pipeline(list(self.steps), self.settings)

    def run(self, table: pd.DataFrame, artifacts: dict[str, Any] | None = None) -> PipelineState:
        state = PipelineState(table=table, artifacts=dict(artifacts or {}))
        for step in self.steps:
            missing = [column for column in step.required_columns if column not in state.table.columns]
            if missing:
                raise KeyError(f"Step '{step.name}' needs columns {missing}")
            rows_before = len(state.table)
            started = time.perf_counter()
            state = step.function(state, self.settings)
            state.history.append(
                StepRecord(
                    name=step.name,
                    rows_before=rows_before,
                    rows_after=len(state.table),
                    columns_after=state.table.shape[1],
                    seconds=round(time.perf_counter() - started, 2),
                )
            )
        return state
