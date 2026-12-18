// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { waitForResult } = require('./index');

const env = { GITHUB_RUN_ID: '101', GITHUB_RUN_ATTEMPT: '2', GITHUB_SHA: 'a'.repeat(40) };
function status(state, source = 'gitlab-pipeline:11', attempt = 2) {
    return { context: 'edgellm/internal-ci', creator: { id: 349994198 }, state,
        description: source + ';github-actions:101:' + attempt };
}

function run(pages) {
    let now = 0;
    return waitForResult(env, async url => {
        const page = pages.shift();
        assert.equal(new URL(url).searchParams.get('page'), String(page.number || 1));
        return page.ok === false ? page : { ok: true, json: async () => page };
    }, async ms => { now += ms; }, () => now);
}

test('a forged success and older attempt cannot override the current failure', async () => {
    const old = status('success', 'gitlab-pipeline:11', 1);
    const forged = { ...status('success'), creator: { id: 1 } };
    const current = Object.assign([status('failure')], { number: 2 });
    const result = await run([[forged, ...Array(99).fill(old)], current]);
    assert.equal(result.state, 'failure');
});

test('a launch failure explains how to proceed without a pipeline ID', async () => {
    const result = await run([[status('error', 'ci-error:launch_unconfirmed')]]);
    assert.equal(result.state, 'error');
    assert.match(result.message, /Rerun/);
});

test('only the pipeline that was observed pending can pass the job', async () => {
    for (const id of [11, 12]) {
        const result = await run([[status('pending')], [status('success', 'gitlab-pipeline:' + id)]]);
        assert.equal(result.state, id === 11 ? 'success' : 'error');
    }
});

test('quota unavailable through the job deadline produces a useful failure', async () => {
    const denied = { ok: false, status: 429, headers: new Headers({ 'retry-after': '8000' }) };
    const result = await run([denied, [status('success')]]);
    assert.equal(result.state, 'error');
    assert.match(result.message, /Timed out/);
});
