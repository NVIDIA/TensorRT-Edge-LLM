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
"""ROUGE scoring with rouge-score alone, matching the evaluate ROUGE metric."""

import json
import sys

import pytest

pytest.importorskip("rouge_score")

from examples.accuracy.scripts import \
    calculate_rouge_score as rouge  # noqa: E402

_PAIRS = (
    ("the cat sat on the mat", "the cat is on the mat"),
    ("the cat", "the cat sat"),
    ("cats running fast", "cat runs fast"),
)


def test_scores_are_unstemmed_f_measures():
    """Each ROUGE type reports the F-measure, not precision or recall."""
    assert rouge.calculate_rouge_score(
        ["the cat sat on the mat"],
        ["the cat is on the mat"]) == pytest.approx({
            "rouge1": 5 / 6,
            "rouge2": 3 / 5,
            "rougeL": 5 / 6,
            "rougeLsum": 5 / 6
        })
    # Precision 1 and recall 2/3 give F-measure 0.8.
    assert rouge.calculate_rouge_score(["the cat"],
                                       ["the cat sat"]) == pytest.approx({
                                           "rouge1":
                                           0.8,
                                           "rouge2":
                                           2 / 3,
                                           "rougeL":
                                           0.8,
                                           "rougeLsum":
                                           0.8
                                       })


def test_scores_do_not_stem():
    """As evaluate's default, inflected forms do not match."""
    assert rouge.calculate_rouge_score(["cats running"],
                                       ["cat runs"])["rouge1"] == 0.0


def test_cli_reports_scores_and_skips_failed_requests(tmp_path, monkeypatch,
                                                      capsys):
    """The CLI prints the lines tests/defs parses and skips failed requests."""
    predictions = tmp_path / "predictions.json"
    references = tmp_path / "references.json"
    predictions.write_text(json.dumps({
        "responses": [{
            "output_text": "a b c"
        }, {
            "output_text":
            "TensorRT Edge LLM cannot handle this request. Fails."
        }, {
            "output_text": "d e f"
        }]
    }),
                           encoding="utf-8")
    references.write_text(json.dumps({
        "requests": [{
            "reference": "a b c"
        }, {
            "reference": "x"
        }, {
            "reference": "d e f"
        }]
    }),
                          encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "calculate_rouge_score.py", "--predictions_file",
        str(predictions), "--references_file",
        str(references), "--rouge_dir", "ignored"
    ])

    result = rouge.main()

    output = capsys.readouterr().out
    assert "Skipped 1/3 entries with error messages" in output
    for line in ("Rouge-1:  1.0000", "Rouge-2:  1.0000", "Rouge-L:  1.0000",
                 "Rouge-Lsum: 1.0000"):
        assert line in output
    assert result["valid_count"] == 2


@pytest.mark.parametrize(("prediction", "reference"), _PAIRS)
def test_matches_the_evaluate_rouge_metric(prediction, reference):
    """Scores equal evaluate's ROUGE metric, which this script replaced."""
    evaluate = pytest.importorskip("evaluate")
    try:
        metric = evaluate.load("rouge")
    except Exception as error:  # noqa: BLE001 - offline hosts cannot load it
        pytest.skip(f"evaluate cannot load its ROUGE metric: {error}")
    expected = metric.compute(predictions=[prediction], references=[reference])
    assert rouge.calculate_rouge_score([prediction],
                                       [reference]) == pytest.approx({
                                           key:
                                           float(expected[key])
                                           for key in rouge.ROUGE_TYPES
                                       })
