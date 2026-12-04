# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Validate CUDA-stub artifacts; process execution belongs to test_common."""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from html.parser import HTMLParser

INJECTION = re.compile(
    r"^\[EDGELLM_CUDA_CHECK\] INJECT api=(\w+) error=(-?\d+)(?:\s|$)",
    re.MULTILINE)
TOOL_FAILURE = re.compile(
    r"^\[EDGELLM_CUDA_CHECK\] (?:CONFIG_ERROR|RESOLVE_ERROR|INTERNAL_ERROR|REPORT_ERROR|ABORT)\b",
    re.MULTILINE)


class SummaryTable(HTMLParser):
    """Read the checker's summary by column name, allowing additional columns."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("th", "td"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate error-count key: {key}")
        result[key] = value
    return result


def _error_code_counts(value):
    if not isinstance(value, dict):
        raise ValueError(
            "Real error codes must be an object of code/count pairs")
    for code, count in value.items():
        if (not re.fullmatch(r"[1-9][0-9]*", code) or type(count) is not int
                or count <= 0):
            raise ValueError(
                "Real errors require positive decimal codes and integer counts"
            )
    return value


def expected_real_errors_text(text):
    """Read an exact per-case allowance; no wildcard API, code, or count."""
    errors = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(errors, dict):
        raise ValueError("Expected real errors must be an object keyed by API")
    for api, counts in errors.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", api):
            raise ValueError(f"Invalid real-error API: {api}")
        if not _error_code_counts(counts):
            raise ValueError(
                f"Expected real-error counts must not be empty: {api}")
    return errors


def summary_statistics_text(text):
    """Keep synthetic hits, real errors by status, and NotReady separate."""
    table = SummaryTable()
    table.feed(text)
    if not table.rows:
        raise ValueError("Missing API summary table")
    columns = table.rows[0]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate summary column")
    for required in ("API", "Injections", "Resolver errors",
                     "Real non-success statuses", "Real error codes",
                     "Not ready"):
        if required not in columns:
            raise ValueError(f"Missing summary column: {required}")
    hits = Counter()
    real_errors = {}
    not_ready = {}
    seen = set()
    for cells in table.rows[1:]:
        if len(cells) != len(columns):
            raise ValueError("Incomplete summary row")
        row = dict(zip(columns, cells))
        api = row["API"]
        if api in seen:
            raise ValueError(f"Duplicate summary API: {api}")
        seen.add(api)
        if int(row["Resolver errors"]) != 0:
            raise ValueError(f"Unresolved CUDA symbol: {api}")
        count = int(row["Injections"])
        if count < 0:
            raise ValueError(f"Negative injection count for {api}")
        if count:
            hits[api] = count
        errors = _error_code_counts(
            json.loads(row["Real error codes"],
                       object_pairs_hook=_unique_object))
        if int(row["Real non-success statuses"]) != sum(errors.values()):
            raise ValueError(
                f"Real-error total does not match code counts for {api}")
        if errors:
            real_errors[api] = errors
        pending = int(row["Not ready"])
        if pending < 0:
            raise ValueError(f"Negative NotReady count for {api}")
        if pending:
            not_ready[api] = pending
    return dict(hits), real_errors, not_ready


def summary_injections_text(text):
    return summary_statistics_text(text)[0]


def summary_injections(path):
    """Read an existing report, also used by offline report generation."""
    return summary_injections_text(path.read_text())


def validate_cuda_stub_result(case, execution, xml_text, summary_text):
    """Validate one completed command and its artifacts without launching tools."""
    result = {
        "case": case,
        "returncode": execution["returncode"],
        "expected_real_errors": {},
        "errors": []
    }
    if not execution["success"] or execution["returncode"] != 0:
        result["errors"].append(
            execution.get("error")
            or f"Test process returned {execution['returncode']}")
    log_text = execution["output"]
    result["observed_hits"] = dict(
        Counter(api for api, _ in INJECTION.findall(log_text)))
    if TOOL_FAILURE.search(log_text):
        result["errors"].append(
            "Interposer reported a tool failure or unexpected abort")
    try:
        tree = ET.fromstring(xml_text)
        cases = tree.findall(".//testcase")
        if tree.get("tests") != "1" or len(cases) != 1:
            raise ValueError("Expected exactly one executed GoogleTest case")
        node = cases[0]
        actual = f"{node.get('classname')}.{node.get('name')}"
        if actual != case:
            raise ValueError(f"Expected {case}, got {actual}")
        if (node.get("status") != "run" or node.get("result") != "completed"
                or node.find("skipped") is not None
                or node.find("failure") is not None):
            raise ValueError("Selected case did not complete successfully")
        properties = {
            p.get("name"): p.get("value")
            for p in node.findall("properties/property")
        }
        api = properties["cuda_stub_api"]
        expected = int(properties["cuda_stub_expected_hits"])
        if expected <= 0:
            raise ValueError(
                "A negative case must expect at least one injection")
        result["properties"] = properties
        result["expected_real_errors"] = expected_real_errors_text(
            properties.get("cuda_stub_expected_real_errors", "{}"))
        result["expected_hits"] = {api: expected}
        if result["observed_hits"] != result["expected_hits"]:
            raise ValueError(
                f"Expected {expected} injection(s) into {api}, got {result['observed_hits']}"
            )
    except (ET.ParseError, ValueError, KeyError) as error:
        result["errors"].append(f"Result validation failed: {error}")
    try:
        (result["summary_hits"], result["observed_real_errors"],
         result["not_ready"]) = summary_statistics_text(summary_text)
        if result["summary_hits"] != result["observed_hits"]:
            raise ValueError(
                "HTML injection counts do not match the process log")
        if result["observed_real_errors"] != result["expected_real_errors"]:
            raise ValueError(
                f"Expected real CUDA errors {result['expected_real_errors']}, "
                f"got {result['observed_real_errors']}")
    except ValueError as error:
        result["errors"].append(f"Summary validation failed: {error}")
    result["success"] = not result["errors"]
    return result
