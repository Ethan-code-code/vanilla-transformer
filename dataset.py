import torch
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    """
    BilingualDataset wraps a translation dataset for training Transformer models.

    This dataset prepares:
    - Source (encoder) input with [SOS], [EOS], and padding.
    - Target (decoder) input with [SOS] and padding.
    - Label with target tokens + [EOS] and padding.
    - Encoder and decoder masks.
    - Original texts for debugging/analysis.

    Attributes:
    ----------
    seq_len : int
        Fixed sequence length for padding/truncating inputs.
    ds : Dataset
        Hugging Face dataset containing translation pairs.
    tokenizer_src : Tokenizer
        Tokenizer for the source language.
    tokenizer_tgt : Tokenizer
        Tokenizer for the target language.
    src_lang : str
        Source language code (e.g., 'en').
    tgt_lang : str
        Target language code (e.g., 'de').
    sos_token : torch.Tensor
        Tensor containing the [SOS] token id.
    eos_token : torch.Tensor
        Tensor containing the [EOS] token id.
    pad_token : torch.Tensor
        Tensor containing the [PAD] token id.
    """

    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        """
        Initialize the BilingualDataset with tokenizers, dataset, and configuration.

        Args:
            ds (Dataset): Hugging Face dataset containing translation pairs.
            tokenizer_src (Tokenizer): Source language tokenizer.
            tokenizer_tgt (Tokenizer): Target language tokenizer.
            src_lang (str): Source language code.
            tgt_lang (str): Target language code.
            seq_len (int): Fixed sequence length for batching.
        """
        super().__init__()
        self.seq_len = seq_len
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        # Extract special tokens as tensors
        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):
        """
        Return the number of samples in the dataset.
        """
        return len(self.ds)

    def __getitem__(self, idx):
        """
        Retrieve and process a single sample for Transformer training.

        Processing:
        -----------
        ✅ Tokenizes source and target texts.
        ✅ Adds [SOS], [EOS], and pads to seq_len.
        ✅ Constructs:
            - encoder_input
            - decoder_input
            - label (target with [EOS])
            - encoder_mask
            - decoder_mask (causal + padding mask)
        ✅ Returns original texts for analysis/debugging.

        Raises:
            ValueError: If the tokenized sequence is longer than `seq_len`.

        Returns:
            dict: {
                "encoder_input": torch.Tensor,
                "decoder_input": torch.Tensor,
                "encoder_mask": torch.Tensor,
                "decoder_mask": torch.Tensor,
                "label": torch.Tensor,
                "src_text": str,
                "tgt_text": str,
            }
        """

        # Extract translation pair
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        # Tokenize
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # Compute required padding
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2  # [SOS], [EOS]
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1  # [SOS]

        # Check for overly long sentences
        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sentence is too long")

        # Create encoder input: [SOS] + tokens + [EOS] + padding
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64),
        ], dim=0)

        # Create decoder input: [SOS] + tokens + padding
        decoder_input = torch.cat([
            self.sos_token,
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
        ], dim=0)

        # Create label: tokens + [EOS] + padding
        label = torch.cat([
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
        ], dim=0)

        # Ensure tensor sizes
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        # Create masks
        encoder_mask = (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int()  # (1, 1, seq_len)
        decoder_mask = (
            (decoder_input != self.pad_token).unsqueeze(0).int() &
            causal_mask(decoder_input.size(0))
        )  # (1, seq_len, seq_len)

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

def causal_mask(size):
    """
    Create a causal mask to prevent the decoder from attending to future tokens.

    Returns:
        torch.Tensor: A mask of shape (1, size, size) where:
                      - mask[i, j] = 0 if j > i (future tokens masked)
                      - mask[i, j] = 1 if j <= i
    Example:
    --------
    For size = 4:
    [[1, 0, 0, 0],
     [1, 1, 0, 0],
     [1, 1, 1, 0],
     [1, 1, 1, 1]]
    """
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0
