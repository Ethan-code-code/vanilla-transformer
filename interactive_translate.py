#!/usr/bin/env python3
"""
Interactive Translation Script
============================

Real-time interactive translation using the trained Transformer model.
Perfect for testing and demonstrating the model's capabilities.

Usage:
    python interactive_translate.py
"""

import torch
from pathlib import Path
from tokenizers import Tokenizer
from config import get_config, latest_weights_file_path
from model import build_transformer
from train import greedy_decode

def load_model_and_tokenizers(config, device):
    """Load the trained model and tokenizers"""
    print("🔄 Loading model and tokenizers...")
    
    # Load tokenizers
    tokenizer_src = Tokenizer.from_file(f"tokenizer_{config['lang_src']}.json")
    tokenizer_tgt = Tokenizer.from_file(f"tokenizer_{config['lang_tgt']}.json")
    
    # Build model
    model = build_transformer(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config["seq_len"],
        config["seq_len"],
        d_model=config["d_model"]
    ).to(device)
    
    # Load latest weights
    model_filename = latest_weights_file_path(config)
    if model_filename and Path(model_filename).exists():
        print(f"📁 Loading weights from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        model.eval()
        print("✅ Model loaded successfully!")
    else:
        print("❌ No trained weights found!")
        return None, None, None
    
    return model, tokenizer_src, tokenizer_tgt

def translate_sentence(sentence, model, tokenizer_src, tokenizer_tgt, device, config):
    """Translate a single sentence"""
    # Tokenize source
    source_tokens = tokenizer_src.encode(sentence).ids
    source_tensor = torch.tensor(source_tokens).unsqueeze(0).to(device)
    
    # Create source mask
    source_mask = torch.ones(1, 1, 1, len(source_tokens)).to(device)
    
    # Generate translation
    with torch.no_grad():
        translation_tokens = greedy_decode(
            model, source_tensor, source_mask, 
            tokenizer_src, tokenizer_tgt, 
            config['seq_len'], device
        )
    
    # Decode to text
    translation = tokenizer_tgt.decode(translation_tokens.detach().cpu().numpy())
    
    # Clean up special tokens
    translation = translation.replace('[SOS]', '').replace('[EOS]', '').strip()
    
    return translation

def main():
    print("🌍 Interactive English-Italian Translation")
    print("=" * 50)
    print("Powered by Vanilla Transformer")
    print("Type 'quit' to exit, 'help' for commands\n")
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if (hasattr(torch, 'has_mps') and torch.has_mps) or \
                       (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) else \
             "cpu"
    
    print(f"🖥️  Using device: {device}")
    
    # Load configuration
    config = get_config()
    
    # Load model and tokenizers
    model, tokenizer_src, tokenizer_tgt = load_model_and_tokenizers(config, device)
    
    if model is None:
        print("❌ Failed to load model. Please ensure training is complete.")
        return
    
    print("\n🚀 Ready for translation!")
    print("Enter English sentences to translate to Italian\n")
    
    # Translation history
    history = []
    
    while True:
        try:
            # Get user input
            user_input = input("🇬🇧 English: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\n📖 Available commands:")
                print("  help     - Show this help message")
                print("  history  - Show translation history")
                print("  clear    - Clear translation history")
                print("  quit     - Exit the program")
                print()
                continue
            elif user_input.lower() == 'history':
                if history:
                    print("\n📚 Translation History:")
                    print("-" * 30)
                    for i, (en, it) in enumerate(history[-5:], 1):  # Show last 5
                        print(f"{i}. EN: {en}")
                        print(f"   IT: {it}\n")
                else:
                    print("📚 No translations yet.")
                continue
            elif user_input.lower() == 'clear':
                history.clear()
                print("🧹 History cleared.")
                continue
            
            if not user_input:
                continue
            
            # Translate the sentence
            print("🔄 Translating...")
            translation = translate_sentence(user_input, model, tokenizer_src, tokenizer_tgt, device, config)
            
            # Display result
            print(f"🇮🇹 Italian: {translation}\n")
            
            # Save to history
            history.append((user_input, translation))
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again.\n")

if __name__ == "__main__":
    main()
