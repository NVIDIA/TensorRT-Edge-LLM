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
"""Host-only regressions for the CUDA component result contract; no GPU needed."""

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from defs.utils.cuda_stub import validate_cuda_stub_result


class CudaStubResultValidationTest(unittest.TestCase):

    def setUp(self):
        self.case = "CudaStubInitializationTest.DeviceTensorAllocationFailure"
        self.execution = {
            "returncode":
            0,
            "success":
            True,
            "output": ("[EDGELLM_CUDA_CHECK] INJECT api=cudaMalloc error=2 "
                       "call=1 logical=cudaMalloc\n")
        }
        self.xml = ET.fromstring(
            '<testsuites tests="1"><testsuite><testcase '
            'classname="CudaStubInitializationTest" '
            'name="DeviceTensorAllocationFailure" status="run" result="completed">'
            '<properties><property name="cuda_stub_api" value="cudaMalloc"/>'
            '<property name="cuda_stub_expected_hits" value="1"/>'
            '</properties></testcase></testsuite></testsuites>')
        self.rows = [self.row("cudaMalloc", injections=1)]

    @staticmethod
    def row(api, injections=0, errors=None, not_ready=0):
        errors = errors or {}
        return {
            "API": api,
            "Injections": str(injections),
            "Real non-success statuses": str(sum(errors.values())),
            "Resolver errors": "0",
            "Not ready": str(not_ready),
            "Real error codes": json.dumps(errors)
        }

    def expect_real_errors(self, errors):
        ET.SubElement(self.xml.find(".//properties"),
                      "property",
                      name="cuda_stub_expected_real_errors",
                      value=json.dumps(errors))

    def validate(self):
        columns = list(self.rows[0])
        table = "<table><tr>" + "".join(f"<th>{escape(c)}</th>"
                                        for c in columns) + "</tr>"
        for row in self.rows:
            table += "<tr>" + "".join(f"<td>{escape(row[c])}</td>"
                                      for c in columns) + "</tr>"
        table += "</table>"
        return validate_cuda_stub_result(
            self.case, self.execution, ET.tostring(self.xml,
                                                   encoding="unicode"), table)

    def test_no_real_errors_passes_by_default(self):
        result = self.validate()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["expected_real_errors"], {})
        self.assertEqual(result["observed_real_errors"], {})

    def test_passing_gtest_does_not_hide_dependency_failure(self):
        self.rows.append(self.row("cuLaunchKernel", errors={"1": 1}))
        result = self.validate()
        self.assertFalse(result["success"], result)
        self.assertIn("real CUDA errors", " ".join(result["errors"]))

    def test_real_failure_on_injected_api_is_still_unexpected(self):
        self.rows[0] = self.row("cudaMalloc", injections=1, errors={"2": 1})
        self.assertFalse(self.validate()["success"])

    def test_explicit_api_code_and_count_passes(self):
        expected = {"cuLaunchKernel": {"1": 2, "2": 1}}
        self.expect_real_errors(expected)
        self.rows.append(
            self.row("cuLaunchKernel", errors=expected["cuLaunchKernel"]))
        result = self.validate()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["observed_real_errors"], expected)
        self.assertEqual(result["summary_hits"], {"cudaMalloc": 1})

    def test_allowance_requires_exact_api_code_and_count(self):
        self.rows.append(self.row("cuLaunchKernel", errors={"1": 2}))
        for expected in ({
                "cuLaunchKernel": {
                    "1": 1
                }
        }, {
                "cuLaunchKernel": {
                    "1": 3
                }
        }, {
                "cuLaunchKernel": {
                    "2": 2
                }
        }, {
                "cudaLaunchKernel": {
                    "1": 2
                }
        }, {
                "cuLaunchKernel": {
                    "1": 2,
                    "2": 1
                }
        }):
            with self.subTest(expected=expected):
                props = self.xml.find(".//properties")
                for prop in list(props):
                    if prop.get("name") == "cuda_stub_expected_real_errors":
                        props.remove(prop)
                self.expect_real_errors(expected)
                self.assertFalse(self.validate()["success"])

    def test_additional_api_fails_even_with_allowance(self):
        self.expect_real_errors({"cuLaunchKernel": {"1": 1}})
        self.rows.extend((self.row("cuLaunchKernel", errors={"1": 1}),
                          self.row("cudaMemcpy", errors={"1": 1})))
        self.assertFalse(self.validate()["success"])

    def test_declared_error_must_actually_occur(self):
        self.expect_real_errors({"cuLaunchKernel": {"1": 1}})
        self.assertFalse(self.validate()["success"])

    def test_not_ready_is_reported_without_becoming_a_failure(self):
        self.rows.append(self.row("cudaStreamQuery", not_ready=3))
        result = self.validate()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["not_ready"], {"cudaStreamQuery": 3})
        self.assertEqual(result["observed_real_errors"], {})

    def test_not_ready_does_not_hide_a_real_failure(self):
        self.rows.append(self.row("cudaStreamQuery", not_ready=3))
        self.rows.append(self.row("cuLaunchKernel", errors={"1": 1}))
        self.assertFalse(self.validate()["success"])

    def test_missing_error_evidence_is_rejected(self):
        for column in ("Real non-success statuses", "Real error codes",
                       "Not ready"):
            with self.subTest(column=column):
                row = self.rows[0].copy()
                del self.rows[0][column]
                self.assertFalse(self.validate()["success"])
                self.rows[0] = row

    def test_error_total_must_match_code_counts(self):
        self.rows.append(self.row("cuLaunchKernel", errors={"1": 1}))
        self.rows[-1]["Real non-success statuses"] = "2"
        self.assertFalse(self.validate()["success"])

    def test_malformed_error_declarations_fail(self):
        for expected in ([], None, {
                "cuLaunchKernel": {}
        }, {
                "cuLaunchKernel": {
                    "0": 1
                }
        }, {
                "cuLaunchKernel": {
                    "1": -1
                }
        }, {
                "cuLaunchKernel": {
                    "1": True
                }
        }, {
                "cuLaunchKernel": {
                    "1": "1"
                }
        }):
            with self.subTest(expected=expected):
                self.setUp()
                self.expect_real_errors(expected)
                self.assertFalse(self.validate()["success"])

    def test_malformed_report_error_counts_fail(self):
        for text in ('[]', 'null', '{"1":true}', '{"1":0}', '{"1":1,"1":2}',
                     '{"01":1}', '{"0":1}', 'invalid'):
            with self.subTest(text=text):
                self.rows[0]["Real error codes"] = text
                self.assertFalse(self.validate()["success"])

    def test_existing_execution_and_injection_checks_remain_required(self):
        for failure in ("exit", "injection", "resolver", "skip", "tool"):
            with self.subTest(failure=failure):
                self.setUp()
                if failure == "exit":
                    self.execution.update(success=False, returncode=1)
                elif failure == "injection":
                    self.execution["output"] = ""
                elif failure == "resolver":
                    self.rows[0]["Resolver errors"] = "1"
                elif failure == "skip":
                    ET.SubElement(self.xml.find(".//testcase"), "skipped")
                else:
                    self.execution[
                        "output"] += "[EDGELLM_CUDA_CHECK] ABORT api=cudaFree\n"
                self.assertFalse(self.validate()["success"])


if __name__ == "__main__":
    unittest.main()
