# Vanilla Transformer for English-Italian Translation

A PyTorch implementation of the Transformer architecture for English to Italian translation using the OPUS Books dataset.

## 🚀 Features

- **Complete Transformer Implementation**: Encoder-decoder architecture with multi-head attention
- **English-Italian Translation**: Train on OPUS Books parallel corpus
- **MPS/CUDA Support**: Optimized for both Mac MPS and NVIDIA CUDA
- **Real-time Training Monitoring**: Built-in monitoring tools
- **TensorBoard Integration**: Visualize training progress
- **Checkpoint Management**: Automatic model saving and resuming

## 📊 Model Architecture

- **Model Dimension**: 512
- **Sequence Length**: 350 tokens
- **Batch Size**: 2
- **Total Epochs**: 20
- **Learning Rate**: 0.0001
- **Vocabulary**: Word-level tokenization with special tokens

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone https://github.com/Arifshariar7/vanilla-transformer.git
cd vanilla-transformer
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## 🏋️ Training

### 1. Start Training
```bash
python train.py
```
This will:
- Download OPUS Books dataset automatically
- Train tokenizers for English and Italian
- Start training for 20 epochs
- Save model checkpoints every epoch
- Show real-time progress with loss values

### 2. Monitor Training Progress
```bash
# In a separate terminal
python monitor_training.py
```
This shows:
- GPU/CPU usage
- Memory consumption
- Current epoch and loss
- Training speed

### 3. View Training Metrics
```bash
# Launch TensorBoard
python launch_tensorboard.py
# Then open http://localhost:6006 in your browser
```
View loss curves, training metrics, and validation results.

## 🧪 Testing the Trained Model

**Note**: You need to train the model first before testing. After training, model weights will be saved in `opus_books_weights/` folder.

### 1. Quick Test with Sample Sentences
```bash
python test_model.py
```
Shows example translations for common English phrases.

### 2. Interactive Translation
```bash
python interactive_translate.py
```
Real-time translation session. Type English sentences and get Italian translations.

### 3. Batch Translation from File
```bash
python batch_translate.py --input_file sentences.txt --output_file translations.txt
```
Translate multiple sentences from a text file.

## 📁 Project Structure

```
vanilla-transformer/
├── config.py                 # Configuration settings
├── dataset.py               # Dataset and tokenization
├── model.py                 # Transformer model implementation
├── train.py                 # Training script
├── test_model.py           # Model testing script
├── interactive_translate.py # Interactive translation
├── batch_translate.py       # Batch translation
├── monitor_training.py     # Training monitor
├── launch_tensorboard.py    # TensorBoard launcher
├── requirements.txt         # Dependencies
├── opus_books_weights/     # Trained model weights (created after training)
│   ├── tmodel_00.pt        # Epoch 0 checkpoint
│   ├── tmodel_01.pt        # Epoch 1 checkpoint
│   └── ...                 # Additional checkpoints
├── runs/tmodel/            # TensorBoard logs (created during training)
├── training_logs/          # Training output logs (created during training)
└── tokenizer_*.json        # Trained tokenizers (created during training)
```

## 🎯 Model Testing Examples

### Example 1: Basic Translation
```python
from test_model import translate_sentence

# Translate a sentence
english_text = "Hello, how are you today?"
italian_translation = translate_sentence(english_text)
print(f"English: {english_text}")
print(f"Italian: {italian_translation}")
```

### Example 2: Batch Translation
```python
from test_model import translate_batch

sentences = [
    "Good morning, have a great day!",
    "The weather is beautiful today.",
    "I love learning new languages."
]

translations = translate_batch(sentences)
for en, it in zip(sentences, translations):
    print(f"EN: {en}")
    print(f"IT: {it}\n")
```

## 📈 Training Results

The model was trained for 20 epochs with the following results:
- **Final Loss**: ~2.0-2.5
- **Training Time**: ~20+ hours
- **Model Size**: ~900MB per checkpoint
- **Vocabulary Size**: ~30K tokens (English), ~25K tokens (Italian)

## 🔧 Configuration

Key parameters in `config.py`:
```python
{
    "batch_size": 2,
    "num_epochs": 20,
    "lr": 10**-4,
    "seq_len": 350,
    "d_model": 512,
    "datasource": 'opus_books',
    "lang_src": "en",
    "lang_tgt": "it"
}
```

## 🚀 Complete Workflow

### Step 1: Setup
```bash
git clone https://github.com/Arifshariar7/vanilla-transformer.git
cd vanilla-transformer
pip install -r requirements.txt
```

### Step 2: Train the Model
```bash
# Start training (this will take several hours)
python train.py

# Monitor progress in another terminal
python monitor_training.py

# View metrics in browser
python launch_tensorboard.py
# Open http://localhost:6006
```

### Step 3: Test the Model
```bash
# Quick test
python test_model.py

# Interactive translation
python interactive_translate.py

# Batch translation
python batch_translate.py --input_file sentences.txt
```

## 🚀 Usage Examples

### 1. Test Individual Sentences
```bash
python test_model.py --sentence "Hello world"
```

### 2. Interactive Translation Session
```bash
python interactive_translate.py
# Enter sentences one by one, type 'quit' to exit
```

### 3. Translate Text File
```bash
python batch_translate.py --input_file my_sentences.txt --output_file my_translations.txt
```

## 📊 Performance Monitoring

### Training Metrics
- **Loss Tracking**: Real-time loss visualization
- **GPU Usage**: MPS/CUDA utilization monitoring
- **Memory Usage**: RAM and VRAM consumption
- **Training Speed**: Iterations per second

### Model Evaluation
- **Validation Loss**: Per-epoch validation performance
- **Translation Quality**: Sample translations during training
- **Convergence**: Loss curve analysis

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA/MPS Not Available**:
   - Ensure PyTorch is installed with MPS/CUDA support
   - Check device availability: `python -c "import torch; print(torch.cuda.is_available())"`

2. **Out of Memory**:
   - Reduce batch size in `config.py`
   - Use gradient accumulation
   - Clear cache: `torch.cuda.empty_cache()`

3. **Slow Training**:
   - Use GPU acceleration
   - Increase batch size if memory allows
   - Optimize data loading

### Performance Tips

- **Use GPU**: Training on CPU is very slow
- **Monitor Resources**: Use `monitor_training.py` to track usage
- **Save Checkpoints**: Model saves automatically every epoch
- **Resume Training**: Set `preload: "latest"` in config

## 📚 Model Architecture Details

### Encoder
- 6 layers of multi-head attention
- Position-wise feed-forward networks
- Layer normalization and residual connections

### Decoder
- 6 layers with masked multi-head attention
- Cross-attention to encoder outputs
- Position-wise feed-forward networks

### Attention Mechanism
- 8 attention heads
- Scaled dot-product attention
- Causal masking for autoregressive generation

## 🎓 Learning Resources

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [PyTorch Tutorials](https://pytorch.org/tutorials/) - PyTorch documentation
- [Hugging Face Datasets](https://huggingface.co/datasets) - Dataset documentation

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

For questions or issues, please open an issue on GitHub.

---

**Happy Translating! 🌍➡️🇮🇹**
