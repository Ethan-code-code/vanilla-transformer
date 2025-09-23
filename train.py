
from model import build_transformer
from dataset import BilingualDataset, causal_mask
from config import get_config, get_weights_file_path, latest_weights_file_path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import LambdaLR

import warnings
from tqdm import tqdm
import os
from pathlib import Path

# Huggingface datasets and tokenizers
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

# import torchmetrics
from torch.utils.tensorboard import SummaryWriter



def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    """
    Performs greedy decoding for sequence generation using a trained Transformer model.

    Args:
        model: The Transformer model with `encode`, `decode`, and `project` methods.
        source (torch.Tensor): Source input tensor of shape (1, seq_len) containing token IDs.
        source_mask (torch.Tensor): Source mask tensor of shape (1, 1, 1, seq_len).
        tokenizer_src: Tokenizer for the source language (not used in this function, but typically passed for consistency).
        tokenizer_tgt: Tokenizer for the target language with methods `token_to_id`.
        max_len (int): Maximum length for the generated sequence.
        device (torch.device): Device on which tensors and the model reside.

    Returns:
        torch.Tensor: Tensor of shape (generated_seq_len,) containing the token IDs of the generated sequence,
                      including [SOS] at the start and [EOS] if generated before max_len.
    
    Process:
        - Encodes the source sequence once.
        - Starts decoding with the [SOS] token.
        - At each step:
            - Applies causal masking to maintain autoregressive decoding.
            - Passes the decoder input to the model to get the next token logits.
            - Selects the token with the highest probability (greedy selection).
            - Appends the selected token to the decoder input.
            - Stops if the [EOS] token is generated or max_len is reached.
    """
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask)
    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1) == max_len:
            break

        # build mask for target
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        # calculate output
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        # get next token
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat(
            [decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1
        )

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)


def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step, writer, num_examples=2):
    """
    Runs validation on the Transformer model using greedy decoding and prints example predictions.

    Args:
        model: The Transformer model with `encode`, `decode`, and `project` methods.
        validation_ds (DataLoader): Validation DataLoader yielding batches with source/target tensors and texts.
        tokenizer_src: Tokenizer for the source language (used for consistency, not directly used here).
        tokenizer_tgt: Tokenizer for the target language with `decode` method.
        max_len (int): Maximum length for generated sequences during decoding.
        device (torch.device): Device on which tensors and the model reside.
        print_msg (Callable[[str], None]): Function for printing messages (e.g., `print` or `tqdm.write`).
        global_step (int): Current training step used for logging metrics.
        writer (SummaryWriter): TensorBoard writer for logging validation metrics.
        num_examples (int, optional): Number of validation examples to display. Defaults to 2.

    Process:
        - Sets the model to evaluation mode.
        - For each batch:
            - Encodes the source input.
            - Decodes using greedy decoding until [EOS] or max_len.
            - Decodes the generated IDs to text.
            - Collects and prints the source text, target text, and predicted text.
        - Stops after displaying `num_examples`.
        - (Optional, currently commented) Computes and logs Char Error Rate (CER), Word Error Rate (WER), and BLEU metrics to TensorBoard.

    Returns:
        None
    """
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    try:
        # get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device) # (b, seq_len)
            encoder_mask = batch["encoder_mask"].to(device) # (b, 1, 1, seq_len)

            # check that the batch size is 1
            assert encoder_input.size(
                0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)
            
            # Print the source, target and model output
            print_msg('-'*console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text}")
            print_msg(f"{f'TARGET: ':>12}{target_text}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                print_msg('-'*console_width)
                break
    
    # if writer:
    #     # Evaluate the character error rate
    #     metric = torchmetrics.CharErrorRate()
    #     cer = metric(predicted, expected)
    #     writer.add_scalar('validation cer', cer, global_step)
    #     writer.flush()
    #
    #     # Compute the word error rate
    #     metric = torchmetrics.WordErrorRate()
    #     wer = metric(predicted, expected)
    #     writer.add_scalar('validation wer', wer, global_step)
    #     writer.flush()
    #
    #     # Compute the BLEU metric
    #     metric = torchmetrics.BLEUScore()
    #     bleu = metric(predicted, expected)
    #     writer.add_scalar('validation BLEU', bleu, global_step)
    #     writer.flush()


def get_all_sentences(ds, lang):
    """
    Generator yielding all sentences from the dataset in the specified language.

    This function is used for training the tokenizer by providing an iterator
    over all the sentences in the dataset.

    Args:
        ds (Dataset): Hugging Face dataset object containing parallel translations.
        lang (str): Language code ('en', 'de', etc.) indicating which language to yield.

    Yields:
        str: The sentence in the specified language.
    """
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    """
    Load an existing tokenizer from disk, or build and save a new one if it does not exist.

    Steps:
    ------
    Checks if the tokenizer file for the specified language exists.
    If not found:
        - Initializes a WordLevel tokenizer with [UNK] as the unknown token.
        - Uses whitespace pre-tokenization.
        - Trains the tokenizer on all sentences of the dataset with a minimum frequency.
        - Saves the tokenizer to disk for future use.
    If found:
        - Loads the tokenizer from disk.

    Why use WordLevel with Whitespace PreTokenizer?
    ------------------------------------------------
    - Simplicity for clean datasets (like OPUS).
    - Easier debugging while learning tokenization.

    Args:
        config (dict): Configuration dictionary containing 'tokenizer_file'.
        ds (Dataset): Hugging Face dataset object to train the tokenizer if needed.
        lang (str): Language code ('en', 'de', etc.) for which the tokenizer is built.

    Returns:
        Tokenizer: The trained or loaded tokenizer for the specified language.
    """
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        # Initialize a new tokenizer
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        # Trainer with special tokens and minimum frequency
        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
            min_frequency=2
        )

        # Train tokenizer from sentences
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)

        # Save the tokenizer for future reuse
        tokenizer.save(str(tokenizer_path))
    else:
        # Load the tokenizer if it already exists
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer

def get_ds(config):
    """
    Load, tokenize, and prepare dataloaders for training and validation for Transformer.

    Processing:
    -----------
    Loads the raw parallel translation dataset using Hugging Face datasets.
    Splits dataset into 90% training and 10% validation.
    Builds or loads tokenizers for source and target languages.
    Creates `BilingualDataset` instances for training and validation.
    Determines and prints the maximum tokenized sentence lengths for debugging padding strategy.
    Returns PyTorch dataloaders for training and validation.

    Why compute max lengths?
    -------------------------
    Helps in deciding:
    - Padding strategy.
    - `seq_len` for training.
    - Memory and batching optimization during training.

    Args:
        config (dict): Configuration dictionary containing:
                       - 'datasource': Dataset name.
                       - 'lang_src': Source language code.
                       - 'lang_tgt': Target language code.
                       - 'tokenizer_file': Path pattern for saving/loading tokenizers.
                       - 'seq_len': Sequence length to use in dataset batching.
                       - 'batch_size': Batch size for training.

    Returns:
        tuple: (train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt)
            - train_dataloader: DataLoader for training.
            - val_dataloader: DataLoader for validation.
            - tokenizer_src: Tokenizer for the source language.
            - tokenizer_tgt: Tokenizer for the target language.
    """

    # Load dataset with train split containing parallel translation pairs
    ds_raw = load_dataset(
        config['datasource'],
        f"{config['lang_src']}-{config['lang_tgt']}",
        split='train'
    )

    # Build or load tokenizers for source and target languages
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    # Split dataset into training (90%) and validation (10%)
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    # Wrap datasets with BilingualDataset for batching and tokenization
    train_ds = BilingualDataset(
        train_ds_raw, tokenizer_src, tokenizer_tgt,
        config['lang_src'], config['lang_tgt'],
        config['seq_len']
    )

    val_ds = BilingualDataset(
        val_ds_raw, tokenizer_src, tokenizer_tgt,
        config['lang_src'], config['lang_tgt'],
        config['seq_len']
    )

    # Find and print the maximum tokenized length for src/tgt sentences in the dataset
    max_len_src = 0
    max_len_tgt = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids = tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f'Max length of source sentence: {max_len_src}')
    print(f'Max length of target sentence: {max_len_tgt}')

    # Create PyTorch dataloaders for training and validation
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt


def get_model(config, vocab_src_len, vocab_tgt_len):
    """
    Build and return a Transformer model configured for your translation task.

    This function wraps `build_transformer` using values from your `config`
    to ensure consistent, clean model creation in your training pipeline.

    Args:
        config (dict): Configuration dictionary containing hyperparameters,
                       typically from `get_config()`. It must contain:
                       - "seq_len": Sequence length to use for both source and target.
                       - "d_model": Model dimensionality.
        vocab_src_len (int): Vocabulary size of the source language (e.g., len(tokenizer_src.get_vocab())).
        vocab_tgt_len (int): Vocabulary size of the target language (e.g., len(tokenizer_tgt.get_vocab())).

    Returns:
        Transformer: An initialized Transformer model ready for training.

    Example:
    --------
    config = get_config()
    tokenizer_src, tokenizer_tgt = ... # Load or build your tokenizers
    vocab_src_len = tokenizer_src.get_vocab_size()
    vocab_tgt_len = tokenizer_tgt.get_vocab_size()

    model = get_model(config, vocab_src_len, vocab_tgt_len)
    print(model)
    """
    # Build the Transformer using your provided vocabulary sizes and config values
    model = build_transformer(
        vocab_src_len,                 # Number of unique tokens in the source language
        vocab_tgt_len,                 # Number of unique tokens in the target language
        config["seq_len"],             # Source sequence length
        config["seq_len"],             # Target sequence length (can be different if needed)
        d_model=config["d_model"]      # Dimensionality of the model embeddings
    )
    return model


def train_model(config):
    """
    Train the Transformer model end-to-end on your bilingual dataset.

    This function handles:
    - Device selection and reporting.
    - Dataset loading (train/validation) and tokenizers.
    - Model building, optimizer setup, and checkpoint loading if specified.
    - Training loop with progress bar, tensorboard logging, and validation per epoch.
    - Saving checkpoints at the end of each epoch.

    Args:
        config (dict): Configuration dictionary from `get_config()` controlling hyperparameters,
                       paths, and experiment tracking.

    Example:
    --------
    if __name__ == '__main__':
        warnings.filterwarnings("ignore")
        config = get_config()
        train_model(config)
    """

    # ------------------------- Device Selection -------------------------
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if (hasattr(torch, 'has_mps') and torch.has_mps) or \
                       (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) else \
             "cpu"
    print(f"Using device: {device}")

    if device == 'cuda':
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"Device memory: {mem_gb:.2f} GB")
    elif device == 'mps':
        print("Device name: <mps>")
    else:
        print("NOTE: Using CPU. If you have a GPU, consider using it for faster training.")

    device = torch.device(device)

    # ------------------------- Prepare Output Folder -------------------------
    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)

    # ------------------------- Dataset and Tokenizers -------------------------
    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)

    # ------------------------- Model Initialization -------------------------
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)

    # ------------------------- TensorBoard Logging -------------------------
    writer = SummaryWriter(config['experiment_name'])

    # ------------------------- Optimizer -------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    # ------------------------- Load Checkpoint if Available -------------------------
    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    model_filename = (
        latest_weights_file_path(config) if preload == 'latest' else
        get_weights_file_path(config, preload) if preload else
        None
    )
    if model_filename:
        print(f"Preloading model from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
    else:
        print("No checkpoint found, starting training from scratch.")

 
    # ------------------------- Loss Function -------------------------
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer_src.token_to_id('[PAD]'),
        label_smoothing=0.1
    ).to(device)

    # ------------------------- Training Loop -------------------------
    for epoch in range(initial_epoch, config['num_epochs']):
        torch.cuda.empty_cache()
        model.train()

        batch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch:02d}")
        for batch in batch_iterator:
            # --- Prepare batch ---
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)

            # --- Forward pass ---
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            proj_output = model.project(decoder_output)

            # --- Compute loss ---
            print(f"proj_output dtype: {proj_output.dtype}, device: {proj_output.device}, shape: {proj_output.shape}")
            print(f"label dtype: {label.dtype}, device: {label.device}, shape: {label.shape}")

            loss = loss_fn(
                proj_output.view(-1, tokenizer_tgt.get_vocab_size()),
                label.view(-1)
            )
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})
            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            # --- Backward pass ---
            loss.backward()

            # --- Optimizer step ---
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

        # ------------------------- Validation -------------------------
        run_validation(
            model,
            val_dataloader,
            tokenizer_src,
            tokenizer_tgt,
            config['seq_len'],
            device,
            lambda msg: batch_iterator.write(msg),
            global_step,
            writer
        )

        # ------------------------- Save Checkpoint -------------------------
        model_filename = get_weights_file_path(config, f"{epoch:02d}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)

    print("Training completed successfully.")



# -----------------------------------------------------------
# Entry point for training the Transformer model.
# 
# - Suppresses warnings for cleaner logs during training.
# - Loads training configuration using `get_config()`.
# - Starts model training using `train_model(config)`.
#
# This script prepares the dataset, tokenizer, dataloaders,
# initializes or resumes the Transformer model, and trains it
# with logging and checkpoint saving enabled.
#
# Run this file directly to begin training:
#     python train.py
# -----------------------------------------------------------

if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    config = get_config()
    train_model(config)
