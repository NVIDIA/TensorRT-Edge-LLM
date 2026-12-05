# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contracts for the ``checks`` block of a model-owned case."""

import csv
import io
from types import SimpleNamespace

import pytest
from defs.config import ModelType
from defs.utils import command_execution
from defs.utils.baseline import get_baseline

_PARAM = "llm-Qwen3-0.6B-fp16-mxsl:1024-bs:1-llm_basic"

_ACCURACY_CHECK = {
    "accuracy": {
        "required": ["rouge1", "rouge_l"],
        "max_regression": 0.30,
    },
}


@pytest.fixture(autouse=True)
def _isolated_baseline_env(monkeypatch):
    """Drop inherited baseline settings and the cached BaselineData."""
    for variable in ("BASELINE_CSV", "BASELINE_REQUIRED", "BASELINE_AUTOSAVE",
                     "PROMOTE_BASELINE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(command_execution,
                        "_detected_compute_capability",
                        lambda logger=None: 80)
    yield
    get_baseline()


def _case(checks=None):
    return SimpleNamespace(metric_checks=checks or _ACCURACY_CHECK,
                           param_str=_PARAM,
                           model_type=ModelType.LLM,
                           baseline_required=True)


def _result(rouge1=0.62, rouge_l=0.48):
    return {
        "success": True,
        "output": "",
        "rouge_score": {
            "rouge1": rouge1,
            "rougeL": rouge_l
        },
    }


def _check(config, result):
    command_execution.check_declared_metrics(config, result,
                                             "test_build_and_run")
    return result.get("baseline_regressions", [])


def _baseline_file(path, **columns):
    """Write a baseline CSV holding one recorded run of the case."""
    case_name = (f"tests/defs/test_builder_pipeline.py::"
                 f"test_build_and_run[{_PARAM}]")
    headers = ["Case Name", *columns]
    with open(path, "w", newline="") as handle:
        handle.write("#" + _csv_row(headers))
        handle.write(_csv_row([case_name, *columns.values()]))
    return str(path)


def _csv_row(values):
    buffer = io.StringIO()
    csv.writer(buffer).writerow(list(values))
    return buffer.getvalue()


def test_missing_baseline_fails_by_default():
    """A comparison test must not pass when its baseline is unavailable."""
    failures = _check(_case(), _result())
    assert any("baseline file is unavailable" in f for f in failures)


@pytest.mark.parametrize("value", ["0", "false", "FALSE"])
def test_explicit_opt_out_allows_a_first_measurement(monkeypatch, value):
    """An explicit opt-out permits a first measurement without comparison."""
    monkeypatch.setenv("BASELINE_REQUIRED", value)
    assert _check(_case(), _result()) == []


def test_missing_metric_fails_when_comparison_is_disabled(monkeypatch):
    """The harness still requires declared metrics when comparison is disabled."""
    monkeypatch.setenv("BASELINE_REQUIRED", "0")
    result = _result()
    result["rouge_score"].pop("rougeL")
    failures = _check(_case(), result)
    assert any("required metric rouge_l was not produced" in f
               for f in failures)


def test_zero_accuracy_fails_when_comparison_is_disabled(monkeypatch):
    """The harness still rejects unusable metrics without a comparison."""
    monkeypatch.setenv("BASELINE_REQUIRED", "0")
    failures = _check(_case(), _result(rouge1=0.0))
    assert any("required metric rouge1 has invalid value" in f
               for f in failures)


def test_configured_baseline_file_must_exist(tmp_path, monkeypatch):
    """CI points BASELINE_CSV at a managed file, so a missing one is a failure."""
    monkeypatch.setenv("BASELINE_CSV", str(tmp_path / "absent.csv"))
    failures = _check(_case(), _result())
    assert any("baseline file is unavailable" in f for f in failures)


def test_configured_baseline_must_contain_the_case(tmp_path, monkeypatch):
    """An unknown case in a managed baseline means the case was never recorded."""
    monkeypatch.setenv(
        "BASELINE_CSV",
        _baseline_file(tmp_path / "baseline.csv", accuracy_rouge_1="0.60"))
    other = _case()
    other.param_str = "llm-Qwen3-8B-fp16-mxsl:1024-bs:1-llm_basic"
    failures = _check(other, _result())
    assert any("baseline entry is missing" in f for f in failures)


def test_autosave_seeds_a_configured_baseline(tmp_path, monkeypatch):
    """An explicit opt-out lets a seeding run establish its baseline."""
    csv_path = tmp_path / "baseline.csv"
    monkeypatch.setenv("BASELINE_CSV", str(csv_path))
    monkeypatch.setenv("BASELINE_AUTOSAVE", "1")
    monkeypatch.setenv("BASELINE_REQUIRED", "0")
    assert _check(_case(), _result()) == []
    assert csv_path.is_file()
    assert _PARAM in csv_path.read_text()


def test_required_flag_overrides_autosave(tmp_path, monkeypatch):
    """CI keeps failing on a missing baseline even if seeding is requested."""
    monkeypatch.setenv("BASELINE_CSV", str(tmp_path / "absent.csv"))
    monkeypatch.setenv("BASELINE_AUTOSAVE", "1")
    monkeypatch.setenv("BASELINE_REQUIRED", "1")
    failures = _check(_case(), _result())
    assert any("baseline file is unavailable" in f for f in failures)


def test_recorded_baseline_still_detects_a_regression(tmp_path, monkeypatch):
    """The comparison itself is unchanged once a baseline exists."""
    monkeypatch.setenv(
        "BASELINE_CSV",
        _baseline_file(tmp_path / "baseline.csv",
                       accuracy_rouge_1="0.60",
                       accuracy_rouge_l="0.50"))
    failures = _check(_case(), _result(rouge1=0.20, rouge_l=0.48))
    assert any("REGRESSION rouge1" in f for f in failures)


def test_recorded_baseline_accepts_a_result_within_tolerance(
        tmp_path, monkeypatch):
    """A small drop stays inside the case's declared max_regression."""
    monkeypatch.setenv(
        "BASELINE_CSV",
        _baseline_file(tmp_path / "baseline.csv",
                       accuracy_rouge_1="0.60",
                       accuracy_rouge_l="0.50"))
    assert _check(_case(), _result(rouge1=0.58, rouge_l=0.48)) == []
