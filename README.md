# llama.cpp

> [!NOTE]
> **This is the `deepseek41` branch of a personal llama.cpp fork, not upstream.** It carries the changes used to
> serve DeepSeek V4.1 Flash (Unsloth UD-Q4_K_XL, MXFP4 experts) with the 275 GB of routed experts in system RAM
> (`--n-cpu-moe`) on two consumer GPUs. Branch `base` has only the model-independent part; this branch adds the
> DeepSeek-specific part on top. Rebased on upstream `master` regularly; nothing here is upstream yet unless noted.
>
> **Measured on** 2x RTX 5090 (PCIe 5 x16 each), Threadripper PRO 9975WX (8-channel DDR5, ~234 GB/s read),
> 640k context, DSpark draft. Replay of 27 real agent turns (81-118k context): prefill of the warm turns 179 -> 89 s,
> generation 50.4 -> ~58 t/s, a cold 81k prompt 61 s, a 600k prompt 1271 t/s (from the first version of these patches
> to this branch; upstream alone does not fit ub 8192 at 640k context on this hardware).
>
> | Change | Switch (default) |
> |---|---|
> | **base:** weight staging: large-batch experts uploaded on a second stream into a slot ring, ahead of use | `GGML_SCHED_STAGE` (on), `GGML_SCHED_STAGE_SLOTS` |
> | **base:** expert uploads spread over every GPU's PCIe link (layer i on GPU i % n) | `GGML_SCHED_OFFLOAD_BACKEND=alt` |
> | **base:** staging slots inside the MoE cache (no VRAM of their own) | `LLAMA_MOE_CACHE_STAGE=1:0`, `GGML_SCHED_STAGE_MIN_TOKENS_EXT` |
> | **base:** MXFP4 in the tiled AVX512-VNNI CPU MUL_MAT_ID (3x for 0.5-4k token batches) | `GGML_CPU_TILED_MXFP4` (on) |
> | **base:** MMVF for F32 weights with few rows (MoE routers) up to 8 columns | `GGML_CUDA_MMVF_F32_MAX` |
> | **base:** per-device MoE cache split | `LLAMA_MOE_CACHE_SPLIT=a,b` |
> | **base:** no batch cut at the last user message for append-only clients | `LLAMA_SERVER_LAST_USER_CKPT_MIN=N` |
> | **base:** attention mask filled by 16 threads for large batches | - |
> | **base:** timing logs | `GGML_SCHED_PROF`, `GGML_CPU_PROF` |
> | compressed-attention masks built on the GPU (ops DSV4_VIS_MASK, DSV4_SPARSE_MASK): -ub 8192-16384 fit | `LLAMA_DSV4_GEN_MASK`, `LLAMA_DSV4_SPARSE_MASK` |
> | indexer and attention chunked over the ubatch (PR #33617; #33495 is merged upstream) | `LLAMA_DSV41_ATTN_CHUNK` |
> | lightning indexer mma kernel: 112 keys per block, 8 tokens per key tile | `LLAMA_LI_KV`, `LLAMA_LI_TOK` |
> | hyper-connection projection split over 16 chunks for decode batches; attention tail per chunk | `LLAMA_DSV4_HC_SPLITK`, `LLAMA_DSV41_CHUNK_TAIL` |
> | MXFP8 gather-only type (needed by the Unsloth engram tensors) | - |
> | reasoning_effort values the template does not list are accepted again (revert #32332) | - |
>
> **Launch (the setup measured above):**
> ```
> CUDA_VISIBLE_DEVICES=0,1 LLAMA_MOE_CACHE_SPLIT=0.352,0.648 LLAMA_MOE_CACHE_STAGE=1:0 GGML_SCHED_STAGE_SLOTS=3 \
> GGML_SCHED_OFFLOAD_BACKEND=alt GGML_SCHED_STAGE_MIN_TOKENS_EXT=1025 GGML_OP_OFFLOAD_MIN_BATCH=1024 \
> LLAMA_SERVER_LAST_USER_CKPT_MIN=4096 \
> llama-server -m DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf --jinja -fa on --threads 32 \
>   -ctk f16 -ctv f16 --lazy-mode on --load-mode dio --fit off -ngl 99 --n-cpu-moe 40 -ts 0.48,0.52 \
>   -ot output.weight=CUDA0,per_layer_token_embd.weight=CPU -np 1 -b 8192 -ub 8192 \
>   --moe-cache-mib 27285 --moe-cache-cpu-share 0.85 --ctx-size 655360 \
>   -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99 \
>   --spec-draft-n-cpu-moe 3 -devd CUDA0 --spec-draft-n-ubatch 1024
> ```
> The cache size and split are for 2x 32 GB with a desktop on CUDA0; size them to your free VRAM.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
