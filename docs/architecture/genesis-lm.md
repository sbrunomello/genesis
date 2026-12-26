# Genesis LM architecture

Genesis LM is a decoder-only autoregressive Transformer implemented with PyTorch. Token and learned absolute position embeddings feed pre-normalized residual blocks with multi-head causal attention and GELU feed-forward networks. The output projection is tied to the token embedding. The causal mask blocks future positions. Inference uses temperature sampling with optional top-k filtering.

`ModelConfig` validates vocabulary, width, heads, layers, context, feed-forward width and dropout. The CLI has smoke, development and research inspection profiles. The initial experiment uses a smaller CPU model, because CUDA is not exposed by the installed PyTorch wheel and no benchmark supports a larger research profile yet.

`ByteBPE` starts from the 256 UTF-8 byte symbols and learns deterministic frequent adjacent merges from training documents only. Four explicit IDs are reserved for `<pad>`, `<bos>`, `<eos>`, and `<unk>`; document caches append EOS, while prompt encoding may add BOS/EOS explicitly. Byte fallback preserves arbitrary Unicode; decoding malformed byte sequences uses replacement characters. The versioned vocabulary fingerprint is checked against token caches, and inference rejects tokenizer/checkpoint vocabulary-size mismatches.

Training uses next-token cross-entropy, AdamW, gradient clipping, deterministic per-step batch sampling, held-out validation and atomic checkpoint replacement. The tokenizer command writes fingerprinted token ID caches for all three document splits; cache reads validate dataset and tokenizer hashes. Checkpoints store model and optimizer state, the completed step, and CPU/CUDA RNG states. Resume restores the optimizer and RNG states into the existing model parameter objects, so dropout and update trajectory continue deterministically on the same software/hardware stack. Evaluation runs under inference mode. Training logs are JSON Lines.

The starter corpus is original English experimental content created for Genesis and marked CC0-1.0. It is intentionally tiny and is not a broad language corpus. Its factual questions and paraphrase/generalization evaluation are not evidence of broad knowledge or reasoning.
