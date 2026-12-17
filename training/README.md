# KUMRU-AI LoRA training

This folder contains a starter supervised fine-tuning pipeline for the
Turkish, safety-aware Yusuf Edition.

## Important model distinction

The original `Kumru-2B-Abliterated-Q4_K_M.gguf` remains unchanged and is
not directly fine-tuned by this script. Training uses the matching
Transformers-format full weights published by the same model author:
`fatih-can/Kumru-2B-Abliterated`. This is the training representation of
the same abliterated model, not a switch to a different base model.

After training, the output is a LoRA adapter. It must be merged with the
matching full weights and converted/quantized to GGUF before use in an
app that only accepts GGUF. Pocket AI adapter support has not yet been
verified.

## Run requirements

- A CUDA-capable GPU environment; a phone-only Android 10 / 6 GB device
  is not suitable for this training job.
- Python environment with the packages in `requirements.txt`.
- The dataset at `training/seed.jsonl`.

Install PyTorch for the CUDA version provided by the GPU environment,
then run:

```bash
pip install -r training/requirements.txt
python training/train_lora.py
```

The script stops if CUDA is unavailable. It does not upload model weights
or secrets anywhere.

## Dataset scope

Keep examples focused on helpful Turkish responses, mathematics,
programming, debugging, device safety, and defensive cybersecurity.
Do not add instructions for credential theft, keylogging, RATs, spyware,
unauthorized access, persistence, or evasion.

## Status

This is a starter training pipeline, not a trained model. Training must
be run on a suitable GPU. Evaluate the adapter before merging or
publishing any resulting model.
