# NSVD: Unified Program Parser for Captions and Questions

Course project, Machine Perception, University of Stuttgart, WS 2024/25.

Based on NSVD, Neuro-Symbolic Visual Dialog (Abdessaied, Bâce and Bulling, COLING 2022): [paper](https://aclanthology.org/2022.coling-1.17.pdf), [original code](https://github.com/adnenabdessaied/NSVD). The original README is kept in [ORIGINAL_NSVD_README.md](ORIGINAL_NSVD_README.md).

## The idea

NSVD turns each caption and question of a CLEVR-Dialog into a program and runs it on a symbolic executor. The original model trains a separate parser for captions and one for questions. This project feeds the caption and the dialog history into one shared encoder, so a single network writes both caption and question programs.

## My contributions

- Added segment tokens so the model can tell captions, questions and answers apart (`<CAPTIONSTART>` and `<CAPTIONEND>` around each caption, type-specific tokenization for questions and answers).
- Reworked the data and token structure in `preprocess_dialogs/preprocess.py` for the concatenated input: the history starts from the caption and adds each question-answer pair, then gets padded with `<NULL>` to a fixed length.
- Set the history length so the longest dialog needs no padding, which keeps the input as short as possible.
- Added a question-end token to the stack preprocessing.
- Made caption parser training run on CPU or GPU (`torch.device` instead of hard-coded `.cuda()` calls), so it also trains on a laptop without CUDA.

## Running it

Data preparation, training and evaluation follow the original NSVD workflow described in [ORIGINAL_NSVD_README.md](ORIGINAL_NSVD_README.md). Preprocess the dialogs in concat mode for the shared encoder:

```bash
python preprocess_dialogs/preprocess.py \
  --input_dialogs_json <path>/dialogs_train.json \
  --output_vocab_json results_dir/processed_vocab.json \
  --output_h5_file run_dir_experiment/dialogs_train.h5 \
  --split train --mode concat
```
