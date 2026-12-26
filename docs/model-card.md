# Genesis LM model card

## Intended use

Research instrument for controlled experiments on next-token learning, small-model generation, and explicit individual-memory retrieval. It is not intended for production assistance or reliable factual answers.

## Model

Decoder-only causal Transformer in PyTorch, initialized from random weights. Initial checkpoint configuration: vocabulary 320, width 32, 4 attention heads, 2 layers, context length 64, feed-forward width 64, dropout 0.1; 29,440 trainable parameters. Tokenizer: Genesis byte-level BPE trained from the training split, with reserved pad/BOS/EOS/UNK IDs.

## Training data and process

Twenty short original English educational documents authored for Genesis and marked CC0-1.0. A deterministic document split produced 14 train, 3 validation and 3 test documents; tokenizer merges are trained on train only. Three separately stored CC0 experimental knowledge probes reference held-out source documents and are excluded from the language-model training cache. The Moon relation was also explicitly present in a training dialogue; the cup/liquid and water-vapor/condensation relations were not found in the training split. One development-profile run used seed 17, AdamW, 100 steps, batch size 8 and 51,200 processed tokens on CPU. No pretrained model weights or commercial model inference are used.

## Observed limits

The test split contains only 239 tokens. A smoothed train unigram baseline had lower test loss than the trained neural model on both CPU (4.495 versus 6.143) and RTX 3050 CUDA (4.495 versus 6.081). Generated strings contained malformed UTF-8 replacement characters and fragments. Exact expected-term accuracy was 0/3 for direct questions and 0/3 for rephrased questions on both devices. These results do not support reliable language, factuality, paraphrase, or reasoning claims. The final CPU process peak working set was 277.4 MiB; the CUDA process peak was 1,255.6 MiB including Python and PyTorch runtime overhead. CUDA allocator peak was 21.0 MiB during training.

## Individual memory

The base checkpoint is shared read-only during generation. Persistent memory is stored separately by individual ID and inserted into temporary prompt context. Retrieval and context insertion do not update model parameters. In E02-Memory, each owner retrieved its fact after a separate-process reopen (2/2), each fact appeared in its owner's input context (2/2), and the model generated neither exact fact with or without memory (0/2 in each condition).

## Reproducibility

See [E02](experiments/E02.md), which records the exact command and observed metrics. The checkpoint and generated data are ignored local artifacts and are not committed.
