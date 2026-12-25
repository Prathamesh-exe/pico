# Terminal-Bench 2.0 pilot comparison

Generated: 2026-12-22T18:00:43Z

## Fairness checks

- **PASS** — same selected tasks: pilot-oracle-tb2-20261222 vs pilot-oracle-tb2-20261222: identical task sets
- **PASS** — same dataset digest: pilot-oracle-tb2-20261222: sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b vs reference sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b
- **PASS** — same selected task content hash: pilot-oracle-tb2-20261222: 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56 vs reference 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56
- **PASS** — same n_samples: pilot-oracle-tb2-20261222: 1 vs reference 1
- **PASS** — same attempts_per_task: pilot-oracle-tb2-20261222: 1 vs reference 1
- **PASS** — same timeout_multiplier: pilot-oracle-tb2-20261222: 1.0 vs reference 1.0
- **PASS** — same agent_timeout_multiplier: pilot-oracle-tb2-20261222: None vs reference None
- **PASS** — same verifier_timeout_multiplier: pilot-oracle-tb2-20261222: None vs reference None
- **PASS** — same per-task agent_timeouts_sec: pilot-oracle-tb2-20261222: matching
- **PASS** — same per-task verifier_timeouts_sec: pilot-oracle-tb2-20261222: matching
- **PASS** — same selected tasks: pilot-opencode-tb2-20261222 vs pilot-oracle-tb2-20261222: identical task sets
- **PASS** — same dataset digest: pilot-opencode-tb2-20261222: sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b vs reference sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b
- **PASS** — same selected task content hash: pilot-opencode-tb2-20261222: 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56 vs reference 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56
- **PASS** — same n_samples: pilot-opencode-tb2-20261222: 1 vs reference 1
- **PASS** — same attempts_per_task: pilot-opencode-tb2-20261222: 1 vs reference 1
- **PASS** — same timeout_multiplier: pilot-opencode-tb2-20261222: 1.0 vs reference 1.0
- **PASS** — same agent_timeout_multiplier: pilot-opencode-tb2-20261222: None vs reference None
- **PASS** — same verifier_timeout_multiplier: pilot-opencode-tb2-20261222: None vs reference None
- **PASS** — same per-task agent_timeouts_sec: pilot-opencode-tb2-20261222: matching
- **PASS** — same per-task verifier_timeouts_sec: pilot-opencode-tb2-20261222: matching
- **PASS** — same selected tasks: pilot-pico-tb2-20261222 vs pilot-oracle-tb2-20261222: identical task sets
- **PASS** — same dataset digest: pilot-pico-tb2-20261222: sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b vs reference sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b
- **PASS** — same selected task content hash: pilot-pico-tb2-20261222: 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56 vs reference 7dc45b2e66d397f63b64a114645fcaaf4aa26660f0ac5c10a1177a12a592dd56
- **PASS** — same n_samples: pilot-pico-tb2-20261222: 1 vs reference 1
- **PASS** — same attempts_per_task: pilot-pico-tb2-20261222: 1 vs reference 1
- **PASS** — same timeout_multiplier: pilot-pico-tb2-20261222: 1.0 vs reference 1.0
- **PASS** — same agent_timeout_multiplier: pilot-pico-tb2-20261222: None vs reference None
- **PASS** — same verifier_timeout_multiplier: pilot-pico-tb2-20261222: None vs reference None
- **PASS** — same per-task agent_timeouts_sec: pilot-pico-tb2-20261222: matching
- **PASS** — same per-task verifier_timeouts_sec: pilot-pico-tb2-20261222: matching
- **PASS** — all model-backed runs use the permitted model slug: slugs=['opencode-go/deepseek-v4.1-flash']
- **PASS** — all model-backed runs use the same endpoint: base_urls=['https://opencode.ai/inference/go/openai/v1']
- **PASS** — observed response model IDs match DeepSeek V4.1 Flash: observed=['deepseek-v4.1-flash', 'opencode-go/deepseek-v4.1-flash']

## Overall metrics

| Experiment | Role | Model | Version | Trials | Passed | Pass rate | Failed | Errors | Timeouts | Mean total (s) | Mean agent (s) | Tokens total | Mean tokens/trial | Cost USD | Tool calls total | Mean tools/trial |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot-oracle-tb2-20261222 | Oracle | model-free | 1.0.0 | 10 | 9 | 90.0% | 1 | 0 | 0 | 131.1 | 75.8 | n/a | n/a | n/a | n/a | n/a |
| pilot-opencode-tb2-20261222 | OpenCode-v2 | opencode-go/deepseek-v4.1-flash | 2.4.2 | 10 | 7 | 70.0% | 2 | 1 | 0 | 314.4 | 169.2 | 3,612,097 | 401,344.1 | n/a | 114 | 12.7 |
| pilot-pico-tb2-20261222 | Pico | opencode-go/deepseek-v4.1-flash | 0.1.0 | 10 | 7 | 70.0% | 2 | 1 | 0 | 183.7 | 142.9 | 2,332,978 | 259,219.8 | n/a | 128 | 14.2 |

## Per-task rewards

| Task | Category | Difficulty | Oracle | OpenCode-v2 | Pico |
|---|---|---|---|---|---|
| adaptive-rejection-sampler | scientific-computing | medium | PASS (1.0) | FAIL (0.0) | FAIL (0.0) |
| chess-best-move | games | medium | PASS (1.0) | PASS (1.0) | FAIL (0.0) |
| crack-7z-hash | security | medium | PASS (1.0) | PASS (1.0) | PASS (1.0) |
| git-leak-recovery | software-engineering | medium | PASS (1.0) | PASS (1.0) | PASS (1.0) |
| large-scale-text-editing | file-operations | medium | PASS (1.0) | FAIL (0.0) | PASS (1.0) |
| modernize-scientific-stack | scientific-computing | medium | PASS (1.0) | PASS (1.0) | PASS (1.0) |
| polyglot-c-py | software-engineering | medium | PASS (1.0) | PASS (1.0) | PASS (1.0) |
| qemu-startup | system-administration | medium | FAIL (0.0) | ERROR | ERROR |
| sqlite-db-truncate | debugging | medium | PASS (1.0) | PASS (1.0) | PASS (1.0) |
| write-compressor | software-engineering | hard | PASS (1.0) | PASS (1.0) | PASS (1.0) |

## Per-task efficiency

Cell format: `reward; agent seconds; total tokens; tool calls; steps` (unavailable metrics show `n/a`).

| Task | Oracle | OpenCode-v2 | Pico |
|---|---|---|---|
| adaptive-rejection-sampler | PASS (1.00); 51.6; n/a; n/a; n/a | FAIL (0.00); 314.5; 242,729; 6; n/a | FAIL (0.00); 209.0; 25,999; 4; 3 |
| chess-best-move | PASS (1.00); 12.5; n/a; n/a; n/a | PASS (1.00); 95.3; 105,818; 8; n/a | FAIL (0.00); 251.7; 855,399; 30; 30 |
| crack-7z-hash | PASS (1.00); 604.1; n/a; n/a; n/a | PASS (1.00); 574.4; 2,586,399; 47; n/a | PASS (1.00); 213.9; 736,558; 31; 23 |
| git-leak-recovery | PASS (1.00); 0.7; n/a; n/a; n/a | PASS (1.00); 21.6; 57,379; 8; n/a | PASS (1.00); 26.8; 49,005; 10; 8 |
| large-scale-text-editing | PASS (1.00); 0.6; n/a; n/a; n/a | FAIL (0.00); 56.6; 91,048; 8; n/a | PASS (1.00); 246.5; 171,473; 16; 13 |
| modernize-scientific-stack | PASS (1.00); 1.0; n/a; n/a; n/a | PASS (1.00); 26.7; 55,941; 9; n/a | PASS (1.00); 11.5; 19,637; 7; 4 |
| polyglot-c-py | PASS (1.00); 0.7; n/a; n/a; n/a | PASS (1.00); 85.5; 133,544; 7; n/a | PASS (1.00); 182.2; 299,896; 16; 14 |
| qemu-startup | FAIL (0.00); 55.9; n/a; n/a; n/a | ERROR (n/a); n/a; n/a; n/a; n/a | ERROR (n/a); n/a; n/a; n/a; n/a |
| sqlite-db-truncate | PASS (1.00); 0.8; n/a; n/a; n/a | PASS (1.00); 76.4; 70,442; 8; n/a | PASS (1.00); 48.6; 86,964; 7; 7 |
| write-compressor | PASS (1.00); 30.4; n/a; n/a; n/a | PASS (1.00); 271.5; 268,797; 13; n/a | PASS (1.00); 96.3; 88,047; 7; 6 |

## Failure analysis

### Oracle (Oracle)

- `qemu-startup` — failed (reward=0.00)

### OpenCode-v2 (OpenCode-v2)

- `adaptive-rejection-sampler` — failed (reward=0.00)
- `large-scale-text-editing` — failed (reward=0.00)
- `qemu-startup` — error (reward=n/a) — NonZeroAgentExitCodeError: Command failed (exit 100): apt-get update && apt-get install -y curl nodejs npm
stdout: Hit:1 http://deb.debian.org/debian bullseye InRelease
Get:2 http://deb.debian.org/debian-security bullseye-security InRelease [27.1 kB]
Hit:3 http://deb

### Pico (Pico)

- `adaptive-rejection-sampler` — failed (reward=0.00) — complete
- `chess-best-move` — failed (reward=0.00) — max_steps
- `qemu-startup` — error (reward=n/a) — NonZeroAgentExitCodeError: Command failed (exit 100): apt-get update && apt-get install -y python3-pip python3-venv ca-certificates
stdout: Hit:1 http://deb.debian.org/debian bullseye InRelease
Get:2 http://deb.debian.org/debian-security bullseye-security InRelease [

## Head-to-head notes

- Oracle non-passes (investigate infrastructure/verifier): `qemu-startup`
- Pass rate on Oracle-verified tasks only (excludes tasks where the Oracle did not pass): Oracle: 9/9 (100.0%); OpenCode-v2: 7/9 (77.8%); Pico: 7/9 (77.8%)
- Pico passes where OpenCode-v2 does not: `large-scale-text-editing`
- OpenCode-v2 passes where Pico does not: `chess-best-move`
- Both failed: `adaptive-rejection-sampler`, `qemu-startup`

## Notes and limitations

- Pass = verifier reward >= 1.0. Errors/timeouts/no-reward trials count as not passed in the pass-rate denominator.
- Oracle is model-free; token, cost, and tool-call metrics are unavailable by design.
- Pico omits cost because the provider does not return a priced cost; token usage is recorded from API usage fields.
- Tool calls are counted from Pico's `pico_summary.json` and from ATIF trajectories when an agent emits them; agents without either show `n/a`.
- OpenCode-v2 internal/native tool accounting can differ from Pico's agent-level tool dispatcher, so treat tool counts as descriptive, not strictly identical instruments.
- These are pilot results on the deterministic 10-task subset, not the full 89-task Terminal-Bench 2.0 suite.

