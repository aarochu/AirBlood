# AirBlood

**Large language models in very little memory, on the CPU: Qwen3 4B in under 1 GB, or 0.26 GB at 4-bit.
About 3x faster per token than a tuned AirLLM on the same CPU, and about 20x faster than its defaults**
([how that was measured](#compared-with-the-original)).

A port of [AirLLM](https://github.com/lyogavin/airllm) 4.0.1 (Apache-2.0) to Blood 0.0.24. It runs a language
model one layer at a time: each layer's weights are mapped from disk, used, and unmapped, so memory
holds one layer and the attention cache rather than the whole model.

AirLLM leaves tokenizing, the decoder maths and sampling to Hugging Face `transformers`, PyTorch and
bitsandbytes. This port has none of those, so it does them itself.

## Use

You need [Blood](https://github.com/anomalyco/blood) 0.0.24. This has only been built and run on Linux (WSL2).

```sh
git clone https://github.com/aarochu/AirBlood && cd AirBlood
blood build -o ./airllm
./airllm generate MODEL_DIR -p "Why is the sky blue?" --chat -n 100
./airllm generate MODEL_DIR -p "Once upon a time" --compression 4bit --shards-dir /big/disk
./airllm split MODEL_DIR --compression 8bit
```

`MODEL_DIR` is a Hugging Face checkpoint already on disk (`config.json`, `tokenizer.json`,
`*.safetensors`). The first run splits it into one file per layer, in `MODEL_DIR` unless `--shards-dir`
says otherwise. The files are AirLLM's own format, and each program can use the other's.

`tokenize` and `detokenize` turn text into token ids and back, and `logits` writes raw scores.
`airllm generate --help` lists the rest: `--temperature`, `--top-k`, `--top-p`, `--seed`, `--no-prefetch`,
`--profile`, `--delete-original`. That last one permanently removes the original weights as they are split.

Unlike AirLLM, which follows the model's `generation_config.json`, this port takes the best token every
time unless `--temperature` is given.

## What is covered

| | |
|---|---|
| Models | Llama, Mistral, Qwen2, Qwen3 (text) |
| Weights | safetensors, one file or sharded: F32, F16, BF16 |
| Tokenizers | `tokenizer.json`: byte-level BPE (GPT-2, Llama 3, Qwen) and SentencePiece-style BPE |
| Compression | 4-bit NF4 and 8-bit, as bitsandbytes writes them |
| Rope scaling | none, linear, llama3 |
| Other | attention cache, sliding window, read-ahead, interrupted splits resume, free-space check |

## What is not

- **GPU.** Everything runs on the CPU. Blood has no CUDA or Metal binding, so this would need native code.
- Mixture-of-experts, vision, Kimi, Flash-Next, ChatGLM, Baichuan, InternLM and other architectures.
- AirLLM's LoRA training and its MLX (Apple) backend.
- More than one prompt at a time.
- Downloading models from Hugging Face, and PyTorch `.bin` checkpoints.
- Chat templates in general. `--chat` knows only the ChatML layout Qwen uses.

Anything unsupported in `config.json` or `tokenizer.json` is refused with a message.

## Compared with the original

Four small random models (one per architecture), run by the unmodified original and by this port:

- Token ids and decoded text are the same for all 15 test texts with each tokenizer.
- The 24 greedy tokens are the same for every model, uncompressed, 4-bit and 8-bit.
- Scores differ by at most 6e-6 when both read AirLLM's split files.
- The port's uncompressed and 4-bit split files are byte-identical to AirLLM's. In its 8-bit files, 577 of
  about 660,000 codes differ in the three fp16/bf16 models. Each is a value exactly halfway between two
  steps, which the original's GPU rounds either way. That moves scores by up to 0.09 (the largest are
  about 4), and did not change any of the greedy tokens.

A real model, Qwen3 4B (8 GB, bf16), 28-token prompt and 9 tokens, in WSL2 on a 12-thread laptop
with an RTX 5060 (8 GB), weights already in the file cache:

| | First token | Each later token | Peak memory |
|---|---|---|---|
| **Blood, CPU** | 0.8 s | 0.22-0.27 s | 0.81 GB |
| **Blood, CPU, 4-bit** | 0.8-1.0 s | 0.27-0.36 s | 0.26 GB |
| **Blood, CPU, 8-bit** | 0.9 s | 0.31 s | 0.43 GB |
| AirLLM defaults, CPU | 10.2 s | 5.7 s | 2.8 GB |
| AirLLM defaults, GPU | 11.6 s | 5.6 s | 3.5 GB + 1.0 GB GPU |
| AirLLM tuned, CPU | 3.9 s | 0.72 s | 2.8 GB |
| AirLLM tuned, GPU | 2.2 s | 1.11 s | 3.5 GB + 1.0 GB GPU |
| AirLLM tuned, GPU, 4-bit | 2.6 s | 0.52 s | 2.0 GB + 1.0 GB GPU |
| AirLLM tuned, GPU, 8-bit | 4.6 s | 0.86 s | 2.1 GB + 1.6 GB GPU |

"Tuned" is `clean_memory_per_layer=False`: by default AirLLM spends most of its time emptying memory
after every layer. AirLLM's rows are single runs; Blood's are ranges over two sets of three. Peak
memory counts mapped file pages in both.

- Scores for the uncompressed 4B model differ by at most 4e-5 (the largest is 29.5), and the best token
  is the same at all 28 positions. The 9 tokens match in all three forms when the original computes in float32.
- In its default bf16 the original picks a different second token at 4-bit. This port always computes in f32.
- With the file cache emptied, the first token takes about 3.1 s (1.8 s at 4-bit, 2.1 s at 8-bit). Read-ahead made no
  measurable difference on this disk.
- Splitting the 4B model took 13 s, 22 s at 4-bit and 32 s at 8-bit. The original's splitting was not timed.

## Files

| File | |
|---|---|
| `checkpoint.blood` | safetensors reading and headers |
| `split.blood` | one file per layer |
| `quant.blood` | the two compressed forms |
| `kernels.blood` | matrix products, norms, softmax |
| `engine.blood` | the decoder and its cache |
| `config.blood`, `tokenizer.blood`, `sampling.blood` | what their names say |
| `nfc.blood`, `nfc_data.blood` | Unicode composition; the table comes from `compare/gen_nfc.py` |
| `testdata/` | four small random models and what AirLLM made of them |
| `compare/` | the Python scripts that run the original and compare; not needed to use the port |

`blood test` replays `testdata/`. Run it from this directory.

## License

Apache-2.0, like AirLLM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
