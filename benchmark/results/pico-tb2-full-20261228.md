# Pico Terminal-Bench 2.0 Full Run - 2026-12-28

## Run identity

| Item | Value |
| --- | --- |
| Job | `pico-tb2-full-20261228` |
| Dataset | `terminal-bench/terminal-bench-2@latest` version `1.0.0` |
| Dataset digest | `sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b` |
| Tasks | 89 / 89 (all Terminal-Bench 2.0 tasks) |
| Task content SHA-256 | `3f805216b67bf30df0599573794079c0ce2486c9756b1f34072a60891b455446` |
| Agent | Pico `0.1.0` |
| Model | `opencode-go/deepseek-v4.1-flash` via `https://opencode.ai/inference/go/openai/v1` |
| Model API format | `openai_chat_completions` |
| Max steps | 30 |
| Attempts per task | 1 |
| Concurrency | 2 |
| Timeout multiplier | 1.0 |
| Hardware / runtime | Windows-11-10.0.26300-SP0; Python 3.13.18; Docker Docker version 29.9.3, build 5457199; Harbor 0.31.0 |
| Pico source commit | `96c3364f785a3cc78afc79d47bf6cca423bb4ca8` |
| Wheel SHA-256 | `843db94f02fab5f113b97e35c9b93c2fcd840712bd1579de1f06c28702f47884` |
| Started (local) | 2026-12-28T15:29:05.907037 |
| Finished (local) | 2026-12-28T19:43:48.742538 |
| Wall time | 4h 14m 42s |

## Headline results

| Metric | Value |
| --- | ---: |
| Total trials | 89 |
| Passed (reward 1.0) | **55** |
| Raw pass rate (all trials) | **61.8%** (55/89) |
| Failed verifier (reward 0.0) | 30 (33.7%) |
| Agent errors | 2 (2.2%) |
| Environment timeouts | 2 (2.2%) |
| Graded trials (with verifier reward) | 85 |
| Pass rate on graded trials | **64.7%** (55/85) |
| Harbor mean reward (graded trials) | 0.647 |
| No-reward trials | 0 |

## Timing

| Phase | Mean | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Total trial | 342.70s | 238.11s | 12.36s | 1522.75s |
| Agent execution | 221.55s | 142.84s | 10.76s | 1432.52s |
| Verifier | 49.26s | 12.88s | 2.52s | 619.85s |
| Setup | 79.05s | 35.18s | 8.58s | 600.01s |

## Tokens and tools

| Metric | Value |
| --- | ---: |
| Trials with token usage | 85 / 89 |
| Input tokens | 31,820,604 |
| Output tokens | 1,375,170 |
| Total tokens | **33,195,774** |
| Mean total tokens per trial with usage | 390,538.52 |
| Mean input / output tokens per trial | 374,360.05 / 16,178.47 |
| Cache tokens | not reported by Pico/provider |
| Cost | unavailable from endpoint results |
| Tool calls (total) | 1,620 |
| Tool calls per trial with usage | 19.06 |
| Tool calls per passed task | 29.45 |
| Steps | mean 15.21, median 12, max 30 (n=85) |

### Tool calls by tool

| Tool | Calls | Failed calls |
| --- | ---: | ---: |
| `discover_tools` | 1 | 0 |
| `edit_file` | 61 | 1 |
| `find_files` | 5 | 0 |
| `list_dir` | 38 | 1 |
| `read_file` | 103 | 5 |
| `run_shell` | 1219 | 111 |
| `search_files` | 17 | 0 |
| `update_plan` | 85 | 0 |
| `web_search` | 35 | 0 |
| `write_file` | 56 | 2 |

## Exceptions (4)

| Task | Outcome | Exception | Detail |
| --- | --- | --- | --- |
| `mteb-leaderboard` | timeout | `EnvironmentStartTimeoutError` | Environment start timed out after 600.0 seconds |
| `mteb-retrieve` | timeout | `EnvironmentStartTimeoutError` | Environment start timed out after 600.0 seconds |
| `qemu-alpine-ssh` | error | `NonZeroAgentExitCodeError` | Command failed (exit 100): apt-get update && apt-get install -y python3-pip python3-venv ca-certificates stdout: Hit:1 http://deb.debian.org/debian bullseye InRelease Get:2 http://deb.debian.org/debian-security bullseye-security InRelease [27.1 kB] Hit:3 http://deb.debian.org/debian bullseye-updates InRelease Get:4 http://deb.debian.org/debian-security bullseye ... [20005 chars truncated] ...  fetch http://deb.debian.org/debian-security/pool/updates/main/p/python3.9/python3.9-dev_3.9.2-1%2bdeb11 |
| `qemu-startup` | error | `NonZeroAgentExitCodeError` | Command failed (exit 100): apt-get update && apt-get install -y python3-pip python3-venv ca-certificates stdout: Hit:1 http://deb.debian.org/debian bullseye InRelease Get:2 http://deb.debian.org/debian-security bullseye-security InRelease [27.1 kB] Hit:3 http://deb.debian.org/debian bullseye-updates InRelease Get:4 http://deb.debian.org/debian-security bullseye ... [20005 chars truncated] ...  fetch http://deb.debian.org/debian-security/pool/updates/main/p/python3.9/python3.9-dev_3.9.2-1%2bdeb11 |

The two `qemu` tasks failed during Pico installation because Debian bullseye package URLs returned 404; the two `mteb` tasks timed out after 600s starting the Docker environment before the agent ran.

## Results by category

- `data-processing`: 4/4 passed (100.0%)
- `data-querying`: 1/1 passed (100.0%)
- `data-science`: 4/8 passed (50.0%)
- `debugging`: 5/5 passed (100.0%)
- `file-operations`: 3/5 passed (60.0%)
- `games`: 1/1 passed (100.0%)
- `machine-learning`: 2/3 passed (66.7%)
- `mathematics`: 1/4 passed (25.0%)
- `model-training`: 2/4 passed (50.0%)
- `optimization`: 1/1 passed (100.0%)
- `personal-assistant`: 1/1 passed (100.0%)
- `scientific-computing`: 5/8 passed (62.5%)
- `security`: 7/8 passed (87.5%)
- `software-engineering`: 14/26 passed (53.8%)
- `system-administration`: 4/9 passed (44.4%)
- `video-processing`: 0/1 passed (0.0%)

## Results by difficulty

- `easy`: 4/4 passed (100.0%)
- `hard`: 14/30 passed (46.7%)
- `medium`: 37/55 passed (67.3%)

## Failed / non-passing trials

| Task | Outcome | Reward | Stop reason | Steps | Agent s | Tokens | Tool calls |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `adaptive-rejection-sampler` | failed | 0.0 | complete | 4 | 168.8 | 46157 | 5 |
| `build-pmars` | failed | 0.0 | complete | 12 | 31.596 | 102818 | 13 |
| `build-pov-ray` | failed | 0.0 | complete | 11 | 69.116 | 253080 | 25 |
| `caffe-cifar-10` | failed | 0.0 | max_steps | 30 | 968.729 | 1314843 | 42 |
| `circuit-fibsqrt` | failed | 0.0 | complete | 4 | 145.303 | 52597 | 5 |
| `code-from-image` | failed | 0.0 | max_steps | 30 | 174.12 | 661311 | 30 |
| `compile-compcert` | failed | 0.0 | max_steps | 30 | 817.862 | 566045 | 40 |
| `configure-git-webserver` | failed | 0.0 | complete | 7 | 60.564 | 43297 | 6 |
| `dna-insert` | failed | 0.0 | complete | 15 | 201.38 | 265316 | 15 |
| `extract-moves-from-video` | failed | 0.0 | max_steps | 30 | 1106.591 | 412282 | 30 |
| `feal-linear-cryptanalysis` | failed | 0.0 | complete | 2 | 93.111 | 29124 | 4 |
| `filter-js-from-html` | failed | 0.0 | complete | 4 | 231.092 | 65633 | 4 |
| `gcode-to-text` | failed | 0.0 | max_steps | 30 | 316.947 | 1173268 | 30 |
| `gpt2-codegolf` | failed | 0.0 | complete | 10 | 178.232 | 120054 | 12 |
| `install-windows-3-11` | failed | 0.0 | max_steps | 30 | 505.932 | 911542 | 35 |
| `largest-eigenval` | failed | 0.0 | max_steps | 30 | 530.077 | 1019883 | 38 |
| `make-doom-for-mips` | failed | 0.0 | max_steps | 30 | 335.964 | 2193042 | 53 |
| `make-mips-interpreter` | failed | 0.0 | complete | 26 | 315.726 | 1770741 | 43 |
| `model-extraction-relu-logits` | failed | 0.0 | complete | 2 | 106.706 | 24421 | 2 |
| `mteb-leaderboard` | timeout |  |  |  |  |  |  |
| `mteb-retrieve` | timeout |  |  |  |  |  |  |
| `path-tracing` | failed | 0.0 | complete | 12 | 130.478 | 343505 | 12 |
| `path-tracing-reverse` | failed | 0.0 | complete | 10 | 133.215 | 316944 | 17 |
| `pytorch-model-cli` | failed | 0.0 | complete | 18 | 189.665 | 397077 | 29 |
| `qemu-alpine-ssh` | error |  |  |  |  |  |  |
| `qemu-startup` | error |  |  |  |  |  |  |
| `raman-fitting` | failed | 0.0 | complete | 22 | 339.0 | 566847 | 22 |
| `regex-chess` | failed | 0.0 | complete | 6 | 157.859 | 61776 | 6 |
| `rstan-to-pystan` | failed | 0.0 | max_steps | 30 | 634.207 | 506014 | 32 |
| `sam-cell-seg` | failed | 0.0 | complete | 12 | 271.125 | 372516 | 17 |
| `torch-pipeline-parallelism` | failed | 0.0 | complete | 5 | 125.308 | 46363 | 5 |
| `train-fasttext` | failed | 0.0 | max_steps | 30 | 1432.52 | 902617 | 40 |
| `video-processing` | failed | 0.0 | max_steps | 30 | 236.781 | 1216984 | 32 |
| `winning-avg-corewars` | failed | 0.0 | max_steps | 30 | 144.389 | 724598 | 37 |

Failed-trial breakdown: 18 verifier failures after `complete`, 12 failures hit `max_steps`, 2 setup errors, 2 setup timeouts.

## Full per-task results

| Task | Outcome | Reward | Total s | Agent s | Steps | Tokens | Tool calls | Stop reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `adaptive-rejection-sampler` | failed | 0.00 | 255.29 | 168.80 | 4 | 46157 | 5 | complete |
| `bn-fit-modify` | passed | 1.00 | 108.62 | 44.96 | 7 | 40168 | 6 | complete |
| `break-filter-js-from-html` | passed | 1.00 | 95.21 | 61.37 | 11 | 98640 | 11 | complete |
| `build-cython-ext` | passed | 1.00 | 253.70 | 219.55 | 27 | 1040231 | 38 | complete |
| `build-pmars` | failed | 0.00 | 87.54 | 31.60 | 12 | 102818 | 13 | complete |
| `build-pov-ray` | failed | 0.00 | 151.75 | 69.12 | 11 | 253080 | 25 | complete |
| `caffe-cifar-10` | failed | 0.00 | 1047.68 | 968.73 | 30 | 1314843 | 42 | max_steps |
| `cancel-async-tasks` | passed | 1.00 | 208.95 | 164.59 | 14 | 276922 | 14 | complete |
| `chess-best-move` | passed | 1.00 | 274.08 | 225.70 | 25 | 585642 | 27 | complete |
| `circuit-fibsqrt` | failed | 0.00 | 174.78 | 145.30 | 4 | 52597 | 5 | complete |
| `cobol-modernization` | passed | 1.00 | 340.94 | 310.73 | 30 | 860890 | 33 | complete |
| `code-from-image` | failed | 0.00 | 206.34 | 174.12 | 30 | 661311 | 30 | max_steps |
| `compile-compcert` | failed | 0.00 | 889.44 | 817.86 | 30 | 566045 | 40 | max_steps |
| `configure-git-webserver` | failed | 0.00 | 138.63 | 60.56 | 7 | 43297 | 6 | complete |
| `constraints-scheduling` | passed | 1.00 | 72.30 | 17.30 | 4 | 29289 | 5 | complete |
| `count-dataset-tokens` | passed | 1.00 | 363.90 | 327.63 | 30 | 628503 | 33 | max_steps |
| `crack-7z-hash` | passed | 1.00 | 276.84 | 226.45 | 30 | 1238655 | 39 | max_steps |
| `custom-memory-heap-crash` | passed | 1.00 | 112.50 | 61.94 | 12 | 200491 | 20 | complete |
| `db-wal-recovery` | passed | 1.00 | 77.37 | 24.02 | 7 | 42660 | 6 | complete |
| `distribution-search` | passed | 1.00 | 145.30 | 113.13 | 14 | 226268 | 16 | complete |
| `dna-assembly` | passed | 1.00 | 518.36 | 447.61 | 28 | 1054738 | 33 | complete |
| `dna-insert` | failed | 0.00 | 290.87 | 201.38 | 15 | 265316 | 15 | complete |
| `extract-elf` | passed | 1.00 | 151.11 | 103.47 | 17 | 313866 | 21 | complete |
| `extract-moves-from-video` | failed | 0.00 | 1186.81 | 1106.59 | 30 | 412282 | 30 | max_steps |
| `feal-differential-cryptanalysis` | passed | 1.00 | 149.91 | 104.66 | 6 | 115956 | 5 | complete |
| `feal-linear-cryptanalysis` | failed | 0.00 | 122.51 | 93.11 | 2 | 29124 | 4 | complete |
| `filter-js-from-html` | failed | 0.00 | 263.77 | 231.09 | 4 | 65633 | 4 | complete |
| `financial-document-processor` | passed | 1.00 | 244.84 | 175.41 | 21 | 515565 | 29 | complete |
| `fix-code-vulnerability` | passed | 1.00 | 57.29 | 27.14 | 7 | 70540 | 13 | complete |
| `fix-git` | passed | 1.00 | 50.12 | 20.94 | 9 | 75564 | 8 | complete |
| `fix-ocaml-gc` | passed | 1.00 | 815.78 | 416.06 | 19 | 866724 | 20 | complete |
| `gcode-to-text` | failed | 0.00 | 348.03 | 316.95 | 30 | 1173268 | 30 | max_steps |
| `git-leak-recovery` | passed | 1.00 | 93.77 | 22.41 | 6 | 36524 | 9 | complete |
| `git-multibranch` | passed | 1.00 | 162.51 | 105.16 | 16 | 217569 | 15 | complete |
| `gpt2-codegolf` | failed | 0.00 | 279.20 | 178.23 | 10 | 120054 | 12 | complete |
| `headless-terminal` | passed | 1.00 | 174.04 | 130.88 | 7 | 100364 | 9 | complete |
| `hf-model-inference` | passed | 1.00 | 811.54 | 216.34 | 12 | 111895 | 16 | complete |
| `install-windows-3-11` | failed | 0.00 | 676.69 | 505.93 | 30 | 911542 | 35 | max_steps |
| `kv-store-grpc` | passed | 1.00 | 189.02 | 161.59 | 12 | 76118 | 12 | complete |
| `large-scale-text-editing` | passed | 1.00 | 254.84 | 196.99 | 8 | 56078 | 7 | error |
| `largest-eigenval` | failed | 0.00 | 557.36 | 530.08 | 30 | 1019883 | 38 | max_steps |
| `llm-inference-batching-scheduler` | passed | 1.00 | 546.72 | 517.58 | 15 | 440986 | 16 | complete |
| `log-summary-date-ranges` | passed | 1.00 | 40.52 | 10.76 | 4 | 34006 | 4 | complete |
| `mailman` | passed | 1.00 | 552.63 | 468.59 | 29 | 1577245 | 50 | complete |
| `make-doom-for-mips` | failed | 0.00 | 400.55 | 335.96 | 30 | 2193042 | 53 | max_steps |
| `make-mips-interpreter` | failed | 0.00 | 380.86 | 315.73 | 26 | 1770741 | 43 | complete |
| `mcmc-sampling-stan` | passed | 1.00 | 693.36 | 542.18 | 30 | 664568 | 47 | max_steps |
| `merge-diff-arc-agi-task` | passed | 1.00 | 160.72 | 79.19 | 16 | 206827 | 21 | complete |
| `model-extraction-relu-logits` | failed | 0.00 | 143.50 | 106.71 | 2 | 24421 | 2 | complete |
| `modernize-scientific-stack` | passed | 1.00 | 56.99 | 12.76 | 5 | 30586 | 9 | complete |
| `mteb-leaderboard` | timeout |  | 600.67 |  |  |  |  |  |
| `mteb-retrieve` | timeout |  | 600.59 |  |  |  |  |  |
| `multi-source-data-merger` | passed | 1.00 | 874.87 | 41.39 | 6 | 35052 | 8 | complete |
| `nginx-request-logging` | passed | 1.00 | 712.29 | 119.68 | 18 | 278886 | 19 | complete |
| `openssl-selfsigned-cert` | passed | 1.00 | 275.49 | 68.22 | 10 | 75943 | 14 | complete |
| `overfull-hbox` | passed | 1.00 | 371.73 | 140.47 | 19 | 371848 | 31 | complete |
| `password-recovery` | passed | 1.00 | 136.22 | 55.96 | 11 | 224796 | 15 | complete |
| `path-tracing` | failed | 0.00 | 226.35 | 130.48 | 12 | 343505 | 12 | complete |
| `path-tracing-reverse` | failed | 0.00 | 202.22 | 133.22 | 10 | 316944 | 17 | complete |
| `polyglot-c-py` | passed | 1.00 | 141.96 | 88.48 | 7 | 76571 | 6 | complete |
| `polyglot-rust-c` | passed | 1.00 | 191.85 | 99.78 | 10 | 152035 | 9 | complete |
| `portfolio-optimization` | passed | 1.00 | 171.78 | 61.72 | 4 | 33570 | 8 | complete |
| `protein-assembly` | passed | 1.00 | 409.06 | 373.08 | 23 | 628689 | 27 | complete |
| `prove-plus-comm` | passed | 1.00 | 132.89 | 11.18 | 4 | 18091 | 5 | complete |
| `pypi-server` | passed | 1.00 | 128.87 | 94.11 | 15 | 197761 | 18 | complete |
| `pytorch-model-cli` | failed | 0.00 | 666.90 | 189.66 | 18 | 397077 | 29 | complete |
| `pytorch-model-recovery` | passed | 1.00 | 882.06 | 46.67 | 6 | 53497 | 5 | complete |
| `qemu-alpine-ssh` | error |  | 21.64 |  |  |  |  |  |
| `qemu-startup` | error |  | 12.36 |  |  |  |  |  |
| `query-optimize` | passed | 1.00 | 913.29 | 447.56 | 24 | 508989 | 31 | complete |
| `raman-fitting` | failed | 0.00 | 371.42 | 339.00 | 22 | 566847 | 22 | complete |
| `regex-chess` | failed | 0.00 | 192.22 | 157.86 | 6 | 61776 | 6 | complete |
| `regex-log` | passed | 1.00 | 190.83 | 121.62 | 8 | 129457 | 7 | complete |
| `reshard-c4-data` | passed | 1.00 | 371.14 | 142.84 | 11 | 192288 | 19 | complete |
| `rstan-to-pystan` | failed | 0.00 | 701.90 | 634.21 | 30 | 506014 | 32 | max_steps |
| `sam-cell-seg` | failed | 0.00 | 487.09 | 271.12 | 12 | 372516 | 17 | complete |
| `sanitize-git-repo` | passed | 1.00 | 114.17 | 72.41 | 14 | 436985 | 32 | complete |
| `schemelike-metacircular-eval` | passed | 1.00 | 536.65 | 455.89 | 17 | 611024 | 24 | complete |
| `sparql-university` | passed | 1.00 | 110.94 | 32.89 | 7 | 72050 | 6 | complete |
| `sqlite-db-truncate` | passed | 1.00 | 87.50 | 57.08 | 6 | 44207 | 7 | complete |
| `sqlite-with-gcov` | passed | 1.00 | 160.84 | 90.43 | 12 | 90700 | 11 | complete |
| `torch-pipeline-parallelism` | failed | 0.00 | 470.40 | 125.31 | 5 | 46363 | 5 | complete |
| `torch-tensor-parallelism` | passed | 1.00 | 797.87 | 121.89 | 6 | 76556 | 7 | complete |
| `train-fasttext` | failed | 0.00 | 1522.75 | 1432.52 | 30 | 902617 | 40 | max_steps |
| `tune-mjcf` | passed | 1.00 | 237.14 | 185.63 | 16 | 184488 | 18 | complete |
| `video-processing` | failed | 0.00 | 303.55 | 236.78 | 30 | 1216984 | 32 | max_steps |
| `vulnerable-secret` | passed | 1.00 | 68.04 | 23.98 | 9 | 79797 | 8 | complete |
| `winning-avg-corewars` | failed | 0.00 | 208.99 | 144.39 | 30 | 724598 | 37 | max_steps |
| `write-compressor` | passed | 1.00 | 238.11 | 169.27 | 10 | 307721 | 12 | complete |

## Artifacts

- Collected JSON: `benchmark/results/pico-tb2-full-20261228.json`
- Trial CSV: `benchmark/results/pico-tb2-full-20261228.trials.csv`
- Experiment metadata: `benchmark/experiments/pico-tb2-full-20261228.json`
- Structured log: `benchmark/logs/pico-tb2-full-20261228.log`
- Raw Harbor job directory: `benchmark/jobs/pico-tb2-full-20261228/`
