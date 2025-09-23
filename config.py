from pathlib import Path

def get_config():
    """
    Return the default configuration dictionary for Transformer training.

    This configuration centralizes hyperparameters and paths to ensure consistency.

    Returns:
        dict: Configuration with keys:
            - 'batch_size': Batch size for DataLoader.
            - 'num_epochs': Total epochs for training.
            - 'lr': Learning rate for the optimizer.
            - 'seq_len': Fixed sequence length for padding/truncation.
            - 'd_model': Transformer model dimension.
            - 'datasource': Name of the Hugging Face dataset to use.
            - 'lang_src': Source language code (e.g., 'en').
            - 'lang_tgt': Target language code (e.g., 'it').
            - 'model_folder': Folder where model weights will be saved.
            - 'model_basename': Base name for model weight files.
            - 'preload': Which checkpoint to load before training ('latest' or epoch number).
            - 'tokenizer_file': Format string for tokenizer filename (e.g., 'tokenizer_en.json').
            - 'experiment_name': Logging folder for TensorBoard or WandB.
    
    Example:
    --------
    config = get_config()
    print(config["batch_size"])  # 8
    """
    return {
        "batch_size": 2,
        "num_epochs": 20,
        "lr": 10**-4,
        "seq_len": 350,
        "d_model": 512,
        "datasource": 'opus_books',
        "lang_src": "en",
        "lang_tgt": "it",
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel"
    }

def get_weights_file_path(config, epoch: str):
    """
    Construct the file path for saving or loading model weights for a specific epoch.

    Args:
        config (dict): The configuration dictionary from `get_config()`.
        epoch (str): The epoch identifier (e.g., '5', 'latest').

    Returns:
        str: The full path to the weight file.

    Example:
    --------
    config = get_config()
    path = get_weights_file_path(config, '5')
    print(path)  # './opus_books_weights/tmodel_5.pt'
    """
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)

def latest_weights_file_path(config):
    """
    Find the latest weight file from the configured weight folder.

    This function scans the folder for files matching the configured basename
    and returns the most recently sorted file path.

    Args:
        config (dict): The configuration dictionary from `get_config()`.

    Returns:
        str or None: The path to the latest weight file if found, otherwise None.

    Example:
    --------
    config = get_config()
    latest_path = latest_weights_file_path(config)
    if latest_path:
        print(f"Loading weights from {latest_path}")
    else:
        print("No weights found, training from scratch.")
    """
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}*"
    weights_files = list(Path(model_folder).glob(model_filename))

    # If no weights found, return None to indicate training from scratch
    if len(weights_files) == 0:
        return None

    # Sort files alphabetically/numerically to find the latest epoch checkpoint
    weights_files.sort()
    return str(weights_files[-1])
