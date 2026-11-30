# SystemOne decisions with Inkling-2-Mini

`POST /v1/systemone` and `POST /v1/systemone/` score fixed answer labels from the loaded
Inkling model. They do not generate answer tokens. `/v1/chat/completions`, including streaming,
continues to use the same engine and backbone weights. SystemOne is opt-in per request; it does
not change the chat sampler, drafter, model loops or GGUF file.

This is zero-shot label scoring with the existing language-model head. It is not a trained or
calibrated Jev checkpoint. Probabilities describe the supplied options, not general accuracy.
Label order can affect results. Short factual examples are smoke tests, not a quality evaluation.

## Build for an RX 7800 XT

The RX 7800 XT has 16 GB VRAM and uses `gfx1101`. This change targets the existing HIP full-logit
path. It introduces no HIP kernels. Build and runtime validation are separate: a host-only test
does not validate this feature on the card. The implementation was prepared from Strata base
revision `8db8753d55850a1e36cf61db19faf8f08fa90f30` on macOS, without an RX 7800 XT or the GGUF.

Use the requested `unsloth/Inkling-2-Mini-GGUF` file
`Inkling-2-Mini-UD-IQ3_XXS.gguf`. Keep your existing file and placement settings. Record its size,
SHA-256 and download revision; different uploads with the same filename can differ. The smoke
tool below can hash an existing file without loading a second model. No model download is needed
for unit tests. File size is not runtime VRAM use: caches, temporary buffers, the desktop and
other applications need memory too. This guide makes no large-context or fit guarantee on 16 GB.

### Linux

Install the prerequisites in [AMD_HIP.md](AMD_HIP.md#build): a matching ROCm compiler/runtime,
hipBLAS development files, CMake 3.24+, a C++20 host compiler and Git. From this checkout:

```sh
cmake -S engine -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build build-hip --target strata-inkling -j2
build-hip/src/inkling2/strata-inkling --version
```

If the compiler is not found, add
`-DCMAKE_HIP_COMPILER=/path/to/rocm/llvm/bin/clang++` to configure. Use libraries from that ROCm
installation. Do not select `strata`, the Qwen engine, as the build target for this change.

### Windows

Use Visual Studio 2022 Build Tools with the C++ workload, Python 3.10+, CMake, Ninja and Git.
The repository's [Windows HIP build helper](../terminal/tools/hip/build_windows.bat) acquires
TheRock compiler/runtime files. In Command Prompt at the checkout root:

```bat
set "STRATA_HIP_ARCHS=gfx1101"
terminal\tools\hip\build_windows.bat
cmake --build build-hip-win --target strata-inkling -j2
```

The helper builds/packages the other HIP programs first. The explicit second command builds
`build-hip-win\src\inkling2\strata-inkling.exe` from this checkout. A pre-existing build directory
keeps its configured architecture: check `CMakeCache.txt` for `gfx1101`, or use a fresh directory
through the helper's `BUILD_DIR` setting. Keep the matching ROCm DLL directory in `PATH` when
running this binary; the helper's temporary environment ends when it returns. For its default
`.rocm-win` installation, PowerShell can locate the directory:

```powershell
$rocmRoot = & .\.rocm-win\Scripts\rocm-sdk.exe path --root
$env:PATH = "$rocmRoot\bin;$env:PATH"
.\build-hip-win\src\inkling2\strata-inkling.exe --version
```

Do not replace DLLs with files from another ROCm version. If you already have a source-build
environment, use it and build the same `strata-inkling` target.

## Start the patched server

Both the Python server **and** the engine must come from this branch. A released binary does
not contain these C++ changes. An old binary without `INFO readout=1` gives an explicit unsupported
error; the server never falls back to generating a token. No new launcher switch is needed.

The least disruptive route is to copy your existing Inkling run config and change only `exe` to
the absolute path of the new binary. Keep its `args`, model path, `cwd`, tokenizer, GPU/offload,
cache and chat drafting settings. The existing config's `arch` must be `inkling2_loop` and its
`backend` must be `hip`. Start it explicitly from this checkout:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
.venv/bin/python terminal/serve/server.py --engine strata \
  --config strata-inkling-systemone.json --host 127.0.0.1 --port 8080
```

On Windows use `.venv\Scripts\python.exe` instead of `.venv/bin/python`. `--config`, `--host`,
`--port` and `--engine strata` are options of the Python server, not llama.cpp flags. The service
starts one resident engine process. Do not also launch that same config in the app or another
terminal. The [source installation guide](SOURCE_INSTALL.md) describes the difference from an
installed Terminal engine.

If you do not have a run config, this minimal JSON uses actual options from this checkout.
Replace every `/absolute/...` value with your own path (Windows JSON can use forward slashes):

```json
{
  "arch": "inkling2_loop",
  "backend": "hip",
  "exe": "/absolute/Strata/build-hip/src/inkling2/strata-inkling",
  "cwd": "/absolute/Strata",
  "args": ["--native", "/absolute/models/Inkling-2-Mini-UD-IQ3_XXS.gguf",
           "--max-context", "4096", "--parallel", "1"],
  "tokenizer": "/absolute/models/inkling-tokenizer",
  "model_name": "inkling-2-mini",
  "aliases": ["inkling-2-mini-decision"]
}
```

`4096` is a bounded starting configuration, not a measured optimum. Existing automatic placement
still decides which weights/caches fit on the GPU and in RAM. Choose the HIP device with the
existing `--gpu N` engine argument if another card is device 0. Increase parallelism only after
checking memory on your card; one slot queues concurrent requests correctly.

Use your existing Inkling tokenizer. If needed, obtain the matching
[`tokenizer.json`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/tokenizer.json)
and [`chat_template.jinja`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja)
and convert them with the repository tool:

```sh
.venv/bin/python terminal/tools/inkling_tokenizer.py \
  --hf-json /absolute/models/tokenizer.json \
  --template /absolute/models/chat_template.jinja \
  --out /absolute/models/inkling-tokenizer
```

Record the tokenizer/template revision alongside the model. The official template maps
`reasoning_effort: none` to level 0 and does not append a normal answer opener. SystemOne uses
the native renderer and supplies `<|message_model|><|content_text|>` as input, exactly once,
before reading the first label's logits. Turning off written thinking does not reduce model loops.

## HTTP examples

The examples assume local access without authentication. If the server requires a key, add
`-H "Authorization: Bearer $STRATA_API_KEY"`. SystemOne uses the existing authentication, request
body limit (256 MiB by default, configurable with `STRATA_MAX_BODY_MIB`) and JSON error handling.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' --data '{
    "model":"inkling-2-mini",
    "messages":[{"role":"user","content":"Reply with OK only."}],
    "reasoning_effort":"none","max_tokens":128,"stream":false
  }'
```

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' --data '{
    "model":"inkling-2-mini",
    "state":"My subscription was charged twice. Please refund the duplicate charge.",
    "questions":{
      "department":{
        "type":"choice","instructions":"Which team should handle this request?",
        "criteria":{"billing":"Charges, invoices and refunds",
                    "shipping":"Parcel delivery and tracking",
                    "technical":"Software failures and login problems"}
      },
      "refund_requested":{
        "type":"noul","instructions":"Does the customer explicitly request a refund?"
      },
      "urgency":{
        "type":"score","instructions":"How urgent is the request?",
        "criteria":["can wait","this week","today","right now"]
      }
    }
  }'
```

The same POST to `/v1/systemone/` is handled directly, without redirecting. SystemOne returns one
JSON response. It accepts no streaming, tools, images, audio or sampling controls. `stream:false`
and the optional Boolean `diagnostics` are allowed. Other top-level fields are rejected,
including `temperature`, `max_tokens`, `seed`,
`logit_bias` and `messages`; such a request cannot accidentally become a chat generation.

## Contract and limits

| Field | Accepted values |
| --- | --- |
| `model` | Loaded model ID, configured aliases, `inkling-2-mini` or `inkling-2-mini-decision`; omission uses the loaded model. Unknown IDs fail. |
| `state` | String, JSON object or array. |
| `questions` | Object with 1–32 entries. Original IDs are returned unchanged; IDs are not included in prompts. |
| `instructions` | String, object or array. Objects are serialized as stable JSON, never Python representations. |
| Choice `criteria` | Object with 2–16 original option names; descriptions are null, string, object or array. Insertion order assigns labels A–P. |
| Noul `criteria` | Optional object with exactly `false` and `true`; A means false, B means true. |
| Score `criteria` | Array with 2–10 stage descriptions; array order is preserved and indices start at 0. |

Nested JSON values must be finite. Media blocks are not supported. Each question's complete
prompt must fit the engine's actual context; the sum of logical prompt lengths is limited to
four times that context. Neither text nor questions are silently truncated. Label IDs come from
the loaded tokenizer. Every label must be one token and appending it must preserve the complete
tokenized prefix. An incompatible tokenizer fails instead of guessing label IDs.

Each question is evaluated independently against the state. Other questions and answers do not
enter its prompt. User data is JSON-serialized with special-token spellings escaped so it cannot
create model control tokens. This does not guarantee resistance to semantic prompt injection.

`answers[id]` contains:

- Choice: `type`, original `choice` name, a `probabilities` map for all original names, and `confidence`.
- Noul: `type` and `noul`, the probability of true, in [0, 1]; it is not a Boolean threshold decision.
- Score: `type`, expected stage index `score`, ordered `legend`, `probabilities` keyed `"0"` through
  `"n-1"`, and `confidence`.

The response `model` is the actual configured model ID. `usage.input_tokens` is the sum of all
logical question prompts, including control-prefix input tokens. It is **not** a count of newly
computed tokens after cache reuse. `usage.output_tokens` is always 0 because the engine readout
ends before sampling or adding a generated token to history.

With `diagnostics:true`, `diagnostics.questions[id]` reports `input_tokens`,
`computed_input_tokens`, `reused_input_tokens`, `queue_ms`, `prefill_ms` and `readout_ms` for each
independent prompt. Unsupported measurements are null. `diagnostics.total_ms` measures the whole
service call, including validation, rendering and admission/loading work. Queue time includes
the task's wait for Python control/slot admission. Prefill time attributes existing backend
forward-step wall time to the slot; mixed-batch slots can share that time, so do not sum it across
concurrent requests as GPU elapsed time. Readout time covers the host gather/format operation;
GPU-to-host logit transfer is part of the forward/prefill time. These fields do not change scoring.

The server applies stable softmax at fixed temperature 1 over only the offered labels. It does
not softcap the logits a second time. Choice selects the first maximal option on ties. Score is
`sum(index * probability)`, not the argmax. Missing values and NaN/Inf are errors, never a made-up
uniform distribution. Confidence is a concentration measure, not a calibrated accuracy estimate:

```text
choice: (max(p) - 1/n) / (1 - 1/n)
score:  1 - sum(p[i] * abs(i - first_argmax(p))) / (sum(abs(i - (n-1)/2)) / n)
```

Both values are clamped to [0, 1]. See the definitions for
[choice](https://docs.typesafe.ai/primitives/choice),
[noul](https://docs.typesafe.ai/primitives/noul),
[score](https://docs.typesafe.ai/primitives/score) and
[confidence](https://docs.typesafe.ai/confidence).

## Engine readout and cache behavior

The Python wrapper uses the existing engine worker, slot allocation, input pipe and response
reader. The dedicated command is:

```text
BDECIDE <slot> <request_id> <ordered_label_ids_csv> <prompt_ids_csv>
```

`INFO readout=1` advertises support. `vocab` is the actual unpadded logit range. Request IDs
contain up to 64 letters, digits, underscores or hyphens; 2–16 unique label IDs must be in range.
Admission uses the existing `BADM`/`DONE` exchange. A successful response is:

```text
BREAD <slot> <request_id> <ordered_label_logits_csv>
BDONE <slot> 0 readout 0.0 read=<prefill_ms> readout=<gather_ms> reused=<N> computed=<N>
```

After admission, readout errors use `BREADERR <slot> <request_id> <reason>` followed by `BDONE`.
The wrapper checks request identity, number and finiteness of values. Cancellation drains the
owned slot before releasing it, so late data cannot become another request's answer.

The engine requests full logits for decision rows, including labels outside the top 128. It
copies the small requested values before the batch buffer can be reused, then completes the
slot before every sampler/drafter branch. No answer token is added to history.

Existing Inkling checkpoints preserve the complete sequence state. Exact repeated prompts
re-evaluate at least their final input token instead of using stale logits from a prior batch.
With drafting off, chat and decision rows can share a full-logit batch. Chat-only batches retain
the existing candidate path. With a loaded drafter, chat and decision run in separate batches
because draft tap capture is batch-wide; decision batches do not capture draft states. A chat
following a decision on the same slot resets sequence caches, not weights, to avoid stale
drafter context. These choices prioritize correctness and can increase queue/prefill cost;
measure mixed traffic on the target GPU before making performance claims.

## Optional llama-swap routing

Use llama-swap v262 or newer: [v262 added SystemOne POST routing](https://llama-swap.ai/changelog/v262).
Check your installed version with `llama-swap -version` before using it. In this example `/absolute/Strata` is the patched
checkout and the config points to its patched binary. Do not start a second server manually on
the same port when llama-swap owns its lifecycle.

```yaml
healthCheckTimeout: 900
models:
  inkling-2-mini:
    cmd: >-
      /absolute/Strata/.venv/bin/python /absolute/Strata/terminal/serve/server.py
      --engine strata --config /absolute/Strata/strata-inkling-systemone.json
      --host 127.0.0.1 --port 8080
    proxy: http://127.0.0.1:8080
    checkEndpoint: /health
    ttl: 0
    useModelName: inkling-2-mini
    aliases:
      - inkling-2-mini-decision
```

There is one model entry, so both names use the same backend. `ttl:0` prevents automatic idle
unloading. The alias supplies no decision head; the endpoint implements the operation. The proxy
port matches the Strata start command and `/health` is Strata's real health route. These keys
follow the [llama-swap configuration reference](https://llama-swap.ai/docs/reference/config).
Use the matching Windows Python path when running the router on Windows. Keep any authentication
configuration consistent between router and backend. Avoid global llama-swap sampling defaults
that inject unsupported fields into SystemOne bodies.

Save the example as `llama-swap-systemone.yaml` and start the router on a different port:

```sh
llama-swap -config llama-swap-systemone.yaml -listen 127.0.0.1:8081
```

Use the canonical `/v1/systemone` route through llama-swap. Its current
[route table](https://github.com/mostlygeek/llama-swap/blob/main/internal/server/server.go)
registers that spelling; the two-spelling guarantee applies directly to Strata. The smoke tool
records this router-slash check as skipped and never follows a POST redirect.

## Tests and hardware handoff

Run the focused Python tests from the checkout root with its test environment:

```sh
.venv/bin/python -m pytest terminal/serve/test_systemone.py \
  terminal/serve/test_systemone_http.py terminal/serve/test_systemone_protocol.py \
  terminal/tools/test_systemone_smoke.py
.venv/bin/python terminal/tools/systemone_smoke.py --self-test
```

The host-only engine regression runs the actual C++ scheduler with known logit rows and sampler/
drafter traps. It needs no model or GPU:

```sh
cmake -S engine/src/inkling2 -B build-inkling-tests \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_INK_BUILD_READOUT_TESTS=ON
cmake --build build-inkling-tests --target ink_readout_mock -j2
ctest --test-dir build-inkling-tests -R '^ink_readout$' --output-on-failure
```

The optional vertical test drives the real HTTP handler, Python pipe wrapper and C++ scheduler
together with that fake backbone. Its byte tokenizer and known logits test control flow, not
real model predictions:

```sh
STRATA_READOUT_TEST_EXE="$PWD/build-inkling-tests/ink_readout_mock" \
  .venv/bin/python -m pytest terminal/serve/test_systemone_native.py
```

For real model testing, start the patched server once, then run:

```sh
.venv/bin/python terminal/tools/systemone_smoke.py \
  --base-url http://127.0.0.1:8080 --model inkling-2-mini \
  --repeats 5 --output systemone-results.json
```

For routing validation add `--router-url http://127.0.0.1:8081` using your router's actual port.
To record a local POSIX engine process and the exact GGUF add `--engine-pid PID` and
`--model-file /absolute/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`. The latter hashes the file once;
it does not load it as an inference model. Read the API key from the default `STRATA_API_KEY`
environment variable or select another with `--api-key-env NAME`; it is not saved in the report.

The suite checks chat → decision → chat → decision, both POST spellings, all three decision
types, repeated short and longer inputs, concurrent chat/decision, and chat streaming afterward.
It requests diagnostics and records raw responses, logical/reused/newly computed input tokens,
zero output tokens and wall-clock p50/p95 by scenario. Queue/prefill/readout per-task times are
preserved and their sums per multi-question request have separate p50/p95 values. These sums
are not exclusive GPU times across concurrent requests. Repeated inputs must stay within a configurable probability tolerance (`--tolerance`,
default 0.001). Reordering choices is reported as an observation, without an equality guarantee.
The default long input repeats the state 64 times; reduce `--long-repeat` if your configured
context is too small. A context error is recorded as a failure, not silently truncated.

The report explicitly marks unavailable measurements. HTTP output counters and unchanged PID/RSS
alone do not prove zero sampling or one weight allocation. For RX 7800 XT acceptance, pair it
with the engine's executable backend-double tests and actual HIP instrumentation/logs that record:

- One backbone loader/object lifetime for the whole run, with process identity before/after.
- Zero sampler, draft, emitted-token and accepted-token counts per decision; warmup and chat
  counts kept separate.
- Actual GPU memory and new cache/temporary buffers before/after. Do not treat RSS as VRAM or
  evidence of no duplicated weights.
- Queue, prefill and readout timings and newly computed tokens from opt-in diagnostics; do not infer
  them from end-to-end wall time or chat decode tokens/s.

Keep compilation, backend-double tests, direct GPU inference and router inference as separate
results. CUDA, HIP and SYCL builds and the real RX 7800 XT/model/router runs remain hardware/toolchain
handoff checks until they are actually executed. No performance or general decision-quality
claim follows from the host tests.

### Validation performed for this change

On macOS 15.8.1 (Darwin 24.6, arm64), Python 3.12.12, AppleClang 17 and CMake 4.4.3:

- Passed: standalone CMake Release build, including the complete Metal `strata-inkling` target,
  native mocks and default host test targets. `strata-inkling --version` reported 0.1.71.
- Passed: all seven CTest targets, including 10 readout protocol cases and 23 existing prefix cases.
- Passed: 58 focused Python tests (80 subtests), including the vertical HTTP-to-C++ test above;
  117 existing Inkling/chat/streaming/slot/auth/body/context tests (123 subtests).
- Passed: 10 native readout cases under AddressSanitizer and UndefinedBehaviorSanitizer;
  base-versus-patched chat comparison: 26 requests, 240 identical token lines, with drafting on/off.
  Timing fields and the added capability advertisement were excluded from protocol comparison.
- Passed: smoke validator self-test and diff whitespace check.
- Failed after fixes: none in the checks above. The first sandboxed HTTP run could not bind a
  local test port; it passed outside that restriction. An initial unfiltered CTest run lacked five
  unbuilt default test executables; all were built before the successful seven-target run.
- Not run: CUDA/HIP/SYCL builds, real GGUF inference, RX 7800 XT allocation/performance/quality tests
  and real llama-swap forwarding. Those toolchains, the target GPU, model and router were unavailable.

These are host-side correctness results, not RX 7800 XT validation or performance measurements.
