# Genesis LM model card

## Intended use

Research instrument for controlled experiments on next-token learning, small-model generation, and explicit individual-memory retrieval. It is not intended for production assistance or reliable factual answers.

## Model

Decoder-only causal Transformer in PyTorch, initialized from random weights. Initial checkpoint configuration: vocabulary 320, width 32, 4 attention heads, 2 layers, context length 64, feed-forward width 64, dropout 0.1; 29,440 trainable parameters. Tokenizer: Genesis byte-level BPE trained from the training split.

## Training data and process

Twenty short original English educational documents authored for Genesis and marked CC0-1.0. Four complete documents are held out by a deterministic seed; tokenizer merges are trained on the training documents. One reported run used seed 17, AdamW, 100 steps, batch size 8 and 51,200 processed tokens on CPU. No pretrained model weights or commercial model inference are used.

## Observed limits

The held-out split contains only 332 tokens. A smoothed train unigram baseline had lower validation loss than the trained neural model. Generated strings contained malformed UTF-8 replacement characters and fragments. Exact expected-term accuracy on four held-out factual probes was 0/4. These results do not support reliable language, factuality, paraphrase, or reasoning claims. GPU behavior was not measured because the installed PyTorch wheel is CPU-only.

## Individual memory

The base checkpoint is shared read-only during generation. Persistent memory is stored separately by individual ID and inserted into temporary prompt context. Retrieval and context insertion do not update model parameters. The model's ability to use retrieved content was poor and is not established by successful database retrieval.

## Reproducibility

See [E02](experiments/E02.md), which records the exact command and observed metrics. The checkpoint and generated data are ignored local artifacts and are not committed.
