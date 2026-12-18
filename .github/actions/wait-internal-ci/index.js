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

const fs = require('node:fs');
const { setTimeout: sleep } = require('node:timers/promises');

const explanations = new Map([
    ['configuration_error', 'The CI service configuration or permissions need attention. Contact the Edge LLM infrastructure team.'],
    ['authorization_failed', 'The CI bot could not verify this revision. Check the security job and rerun on the current PR head.'],
    ['branch_conflict', 'The CI bot could not verify the internal branch. Contact the Edge LLM infrastructure team.'],
    ['launch_unconfirmed', 'GitLab did not confirm a pipeline. The bot is checking for a late launch. Rerun this job to start a new attempt.'],
    ['pipeline_ambiguous', 'Multiple pipelines matched this attempt. The bot is checking for duplicates. Rerun this job.'],
    ['service_unavailable', 'The CI service could not complete this request after retries. Rerun this job.'],
]);

// One SHA can have statuses from multiple PRs and multiple attempts of this job.
function resultFor(statuses, key, previousId) {
    for (const status of statuses) {
        if (status.context !== 'edgellm/internal-ci' || status.creator?.id !== 349994198) continue;
        const match = /^(gitlab-pipeline:([1-9][0-9]*)|ci-error:([a-z_]+));(github-actions:[1-9][0-9]*:[1-9][0-9]*)$/.exec(status.description);
        if (!match || match[4] !== key) continue;
        if (match[3]) {
            return { state: 'error', message: explanations.get(match[3]) || 'Internal CI could not complete. Contact the Edge LLM infrastructure team.' };
        }
        const id = match[2];
        if (previousId && previousId !== id) {
            return { state: 'error', message: 'Internal pipeline identity changed. Contact the Edge LLM infrastructure team.' };
        }
        const state = status.state;
        if (!['pending', 'failure', 'error', 'success'].includes(state)) {
            return { state: 'error', message: 'The CI bot returned an unknown pipeline state.' };
        }
        return { id, state, message: 'Internal GitLab pipeline ' + id + ' (' + state + ')' };
    }
}

// Leave one minute for the job summary before the runner enforces the two-hour limit.
async function waitForResult(env, request = fetch, pause = sleep, now = Date.now) {
    const key = 'github-actions:' + env.GITHUB_RUN_ID + ':' + env.GITHUB_RUN_ATTEMPT;
    const url = 'https://api.github.com/repos/NVIDIA/TensorRT-Edge-LLM/commits/' + env.GITHUB_SHA + '/statuses?per_page=100&page=';
    const deadline = now() + 119 * 60000;
    let pipelineId;
    while (now() < deadline) {
        let delay = 15000;
        for (let page = 1; now() < deadline; ++page) {
            let statuses;
            try {
                const response = await request(url + page, {
                    headers: { Authorization: 'Bearer ' + env.GH_TOKEN },
                    redirect: 'error',
                    signal: AbortSignal.timeout(15000),
                });
                if (!response.ok) {
                    const reset = Number(response.headers.get('x-ratelimit-reset')) * 1000;
                    const retry = Number(response.headers.get('retry-after')) * 1000;
                    if (response.status === 429 || response.headers.get('x-ratelimit-remaining') === '0' || retry > 0) {
                        delay = Math.max(60000, retry || 0, (reset || 0) - now());
                    } else if (response.status < 500) {
                        return { state: 'error', message: 'Cannot read GitHub commit statuses. Contact the Edge LLM infrastructure team.' };
                    }
                    break;
                }
                statuses = await response.json();
            } catch {
                // A temporary transport failure must not decide the pipeline result.
                break;
            }
            const result = resultFor(statuses, key, pipelineId);
            if (result) {
                if (result.state !== 'pending') return result;
                if (!pipelineId) console.log(result.message);
                pipelineId = result.id;
                break;
            }
            if (statuses.length < 100) break;
        }
        await pause(Math.max(0, Math.min(delay, deadline - now())));
    }
    const detail = pipelineId ? ' for GitLab pipeline ' + pipelineId : ' for this attempt';
    return { state: 'error', message: 'Timed out waiting for a confirmed internal CI result' + detail +
        '. GitHub may be rate limited or the pipeline may still be running. Rerun this job and share the run link with the Edge LLM infrastructure team if it recurs.' };
}

async function main() {
    const result = await waitForResult(process.env);
    fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, result.message + '\n');
    if (result.state === 'success') {
        console.log(result.message);
    } else {
        console.error('::error::' + result.message);
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main().catch(() => {
        console.error('::error::Unable to read or report internal CI status. Share this run with the Edge LLM infrastructure team.');
        process.exitCode = 1;
    });
}

module.exports = { waitForResult };
