#!/bin/bash
# llama.cpp CPU oracle (KL base) for Mellum 2.1 Thinking, issue #2504.
# Build: llama.cpp commit bbc3aab (C:\Development\llama.cpp-nemochonk, has src/models/mellum.cpp), `-dev none` = CPU only.
# Corpus: wikitext-2 LF slice, NO BOS (add_bos_token=false; llama-perplexity does not overwrite chunk token 0 for such vocabs).
# Outputs land in ~/.dotllm/test-cache/token-oracles/mellum21/ (read by MellumRealModelTests).
set -e
cd /c/Development/llama.cpp-nemochonk/build/bin
S=$HOME/.dotllm/models/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF
O=$HOME/.dotllm/test-cache/token-oracles/mellum21
F=$HOME/.dotllm/test-cache/corpora/wikitext-2-raw/wiki.test.lf.raw
mkdir -p "$O"
./llama-perplexity.exe -m $S/Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf -dev none -f $F -c 512  --chunks 32 --kl-divergence-base $O/q6k-wiki-c512.kld  > $O/q6k-wiki-c512.log 2>&1
./llama-perplexity.exe -m $S/Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf -dev none -f $F -c 2048 --chunks 8  --kl-divergence-base $O/q6k-wiki-c2048.kld > $O/q6k-wiki-c2048.log 2>&1
# Q4_K_M (mixed expert banks: Q4_K gate/up, down Q8_0/Q5_0 per layer); the test scores the first 8 chunks.
./llama-perplexity.exe -m $S/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf -dev none -f $F -c 512 --chunks 8 --kl-divergence-base $O/q4km-wiki-c512.kld > $O/q4km-wiki-c512.log 2>&1
echo done > $O/run_kld.done
