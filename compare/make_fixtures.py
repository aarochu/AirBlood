"""Build tiny random checkpoints and record what the ORIGINAL AirLLM produces for them.

Usage: make_fixtures.py OUT_DIR CORPUS_FILE
Each OUT_DIR/<case>/ holds a Hugging Face checkpoint plus `ref/`:
  ids.txt, logits.<tag>.f32 (all positions), greedy.<tag>.txt, texts.json (text -> ids), shards/ (AirLLM's own split)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import (LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

from airllm import AutoModel

HEAD = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|"
TAIL = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN, LLAMA3 = HEAD + r"\p{N}" + TAIL, HEAD + r"\p{N}{1,3}" + TAIL
TEXTS = ["Hello world", "", " ", "  two  spaces  ", "I'm sure we'LL see 12345 tokens.\n\n\tDone!\r\n",
         "caf\u00e9 cafe\u0301 \u1e9b\u0323 \ud55c\uae00 \u1112\u1161\u11ab", "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
         "emoji \U0001f600\U0001f469\u200d\U0001f680 ok", "<|im_start|>user\nhi<|im_end|>\n", "def f(x):\n    return x**2  # sq\n",
         "a\u00a0b\u2003c", "x<|im_end|>", "The quick brown fox jumps over the lazy dog. " * 6,
         "\u00c5\u212b\u0958 q\u0323\u0307 q\u0307\u0323", "\x00\x7f", "</s>a<s> b"]


def byte_level(pattern, nfc, bos, corpus):
    t = Tokenizer(models.BPE())
    if nfc:
        t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=900, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"], show_progress=False))
    if bos:
        t.post_processor = processors.TemplateProcessing(single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 0)])
    return t


def sentencepiece(corpus):
    t = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    t.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    t.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    special = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=900, special_tokens=special, show_progress=False))
    spec = json.loads(t.to_str())
    spec["added_tokens"] = spec["added_tokens"][:3]  # as a real SentencePiece export lists them
    t = Tokenizer.from_str(json.dumps(spec))
    t.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    return t


def cases(corpus):
    base = dict(vocab_size=960, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4,
                max_position_embeddings=512, bos_token_id=0, eos_token_id=2, pad_token_id=0)
    q, l3, sp = byte_level(QWEN, True, False, corpus), byte_level(LLAMA3, False, True, corpus), sentencepiece(corpus)
    rope3 = {"rope_type": "llama3", "rope_theta": 10000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
             "original_max_position_embeddings": 64}
    yield ("llama", LlamaForCausalLM(LlamaConfig(**base, num_key_value_heads=2, rope_parameters=rope3, tie_word_embeddings=False)),
           l3, torch.bfloat16, "5GB")
    yield ("mistral", MistralForCausalLM(MistralConfig(**base, num_key_value_heads=2, sliding_window=6, tie_word_embeddings=False)),
           sp, torch.float16, "5GB")
    yield ("qwen2", Qwen2ForCausalLM(Qwen2Config(**base, num_key_value_heads=4, tie_word_embeddings=True)), q, torch.float32, "300KB")
    yield ("qwen3", Qwen3ForCausalLM(Qwen3Config(**base, num_key_value_heads=1, head_dim=24, tie_word_embeddings=True)),
           q, torch.bfloat16, "120KB")


def run(model, device, ids, new):
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(x, use_cache=False).logits[0].float().cpu()
        out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=new, min_new_tokens=new, do_sample=False,
                             use_cache=True, return_dict_in_generate=True).sequences[0].tolist()
    return logits, out[len(ids):]


def main(out, corpus_file):
    corpus = Path(corpus_file).read_text(encoding="utf-8").splitlines(keepends=True)
    out = Path(out)
    for i, (name, net, tok, dtype, shard) in enumerate(cases(corpus)):
        torch.manual_seed(100 + i)
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(0, 0.12) if p.dim() > 1 else p.uniform_(0.5, 1.5)
        d, ref = out / name, out / name / "ref"
        ref.mkdir(parents=True, exist_ok=True)
        net.to(dtype).save_pretrained(d, max_shard_size=shard)
        spm = name == "mistral"
        PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>" if spm else "<|endoftext|>",
                                eos_token="</s>" if spm else "<|im_end|>").save_pretrained(d)
        tok.save(str(d / "tokenizer.json"))
        ids = [(7 * k * k + 13 * k + 300) % 900 for k in range(21)]
        (ref / "ids.txt").write_text(",".join(map(str, ids)))
        rows = [{"text": s, "ids": tok.encode(s).ids} for s in TEXTS]
        for r in rows:
            r["decoded"] = tok.decode(r["ids"], skip_special_tokens=False)
        (ref / "texts.json").write_text(json.dumps(rows))
        for comp in (None, "4bit", "8bit"):
            tag, device = comp or "full", "cpu" if comp is None else "cuda:0"
            m = AutoModel.from_pretrained(str(d), device=device, dtype=torch.float32, compression=comp,
                                          layer_shards_saving_path=str(ref / "shards"))
            logits, greedy = run(m, device, ids, 24)
            logits.numpy().tofile(ref / f"logits.{tag}.f32")
            (ref / f"greedy.{tag}.txt").write_text(",".join(map(str, greedy)))
            print("CASE", name, tag, tuple(logits.shape), greedy[:6], flush=True)


main(*sys.argv[1:])
