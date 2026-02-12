# English to Nepali Translation using Transformer Model

This project implements a neural machine translation system that translates English text to Nepali using a custom Transformer model with Byte-Pair Encoding (BPE).

## Overview

The model consists of:
- A custom BPE tokenizer implementation for both English and Nepali
- An encoder-decoder Transformer architecture
- Multi-head attention mechanisms
- Cross-attention between encoder and decoder

## Features

- **Custom BPE Tokenizer**: Implements Byte-Pair Encoding from scratch to handle the unique characteristics of English and Nepali languages
- **Transformer Architecture**: Custom implementation of encoder and decoder blocks with multi-head attention
- **Neural Machine Translation**: End-to-end training for English to Nepali translation
- **PyTorch Implementation**: Built using PyTorch for efficient GPU acceleration

## Architecture

### Encoder
- Token and positional embeddings
- Multiple encoder blocks with:
  - Multi-head self-attention
  - Feed-forward networks
  - Layer normalization and residual connections

### Decoder
- Masked self-attention (causal)
- Cross-attention with encoder output
- Feed-forward networks
- Layer normalization and residual connections

### BPE Implementation
- Custom BPE algorithm that learns merge rules from the training data
- Handles special tokens (PAD, SOS, EOS, UNK)
- Efficient encoding and decoding of text sequences

## Model Configuration

- Vocabulary size: 360 tokens
- Sequence length: 308 tokens
- Embedding dimension: 512
- Number of attention heads: 4
- Number of layers: 2
- Dropout rate: 0.2
- Batch size: 128
- Learning rate: 1e-3

## Data

The model uses a parallel corpus of English-Nepali sentence pairs. The training data is loaded from parquet files containing aligned sentences in both languages.

## Training

The model is trained using cross-entropy loss with teacher forcing. During training:
- Source sentences are processed by the encoder
- Target sentences are shifted right for teacher forcing in the decoder
- PAD tokens are ignored during loss calculation
- Adam optimizer is used for parameter updates

## Usage

The model supports both training and inference:
- Training: Processes batches of parallel sentences to update model weights
- Generation: Uses autoregressive decoding to generate translations for new English inputs

## Dependencies

- PyTorch
- Pandas
- Pickle
- Google Colab (for data loading in original implementation)

## Results

The model shows progressive improvement during training, with loss decreasing from ~5.0 to ~0.04 over 100 epochs, indicating successful learning of translation patterns.

## Note

This implementation was originally designed for Google Colab with GPU acceleration. Minor modifications may be needed to run in other environments.