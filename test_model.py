#!/usr/bin/env python3
"""
Model Testing Script
===================

Test the trained Transformer model for English-Italian translation.
Supports single sentence, batch, and interactive translation modes.

Usage:
    python test_model.py --sentence "Hello world"
    python test_model.py --interactive
    python test_model.py --batch sentences.txt
"""

import torch
import argparse
from pathlib import Path
from tokenizers import Tokenizer
from config import get_config, latest_weights_file_path
from model import build_transformer
from dataset import causal_mask
from train import greedy_decode

def load_model_and_tokenizers(config, device):
    """Load the trained model and tokenizers"""
    print("Loading model and tokenizers...")
    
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
        print(f"Loading weights from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        model.eval()
    else:
        print("No trained weights found!")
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

def translate_batch(sentences, model, tokenizer_src, tokenizer_tgt, device, config):
    """Translate a batch of sentences"""
    translations = []
    for sentence in sentences:
        translation = translate_sentence(sentence, model, tokenizer_src, tokenizer_tgt, device, config)
        translations.append(translation)
    return translations

def interactive_translation(model, tokenizer_src, tokenizer_tgt, device, config):
    """Interactive translation mode"""
    print("\n🌍 Interactive Translation Mode")
    print("Enter English sentences to translate to Italian")
    print("Type 'quit' to exit\n")
    
    while True:
        try:
            sentence = input("English: ").strip()
            if sentence.lower() in ['quit', 'exit', 'q']:
                break
            
            if not sentence:
                continue
                
            translation = translate_sentence(sentence, model, tokenizer_src, tokenizer_tgt, device, config)
            print(f"Italian: {translation}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

def batch_translation_from_file(input_file, output_file, model, tokenizer_src, tokenizer_tgt, device, config):
    """Translate sentences from a file"""
    print(f"Reading sentences from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    
    print(f"Translating {len(sentences)} sentences...")
    translations = translate_batch(sentences, model, tokenizer_src, tokenizer_tgt, device, config)
    
    print(f"Writing translations to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for sentence, translation in zip(sentences, translations):
            f.write(f"EN: {sentence}\n")
            f.write(f"IT: {translation}\n\n")
    
    print("Translation complete!")

def main():
    parser = argparse.ArgumentParser(description='Test the trained Transformer model')
    parser.add_argument('--sentence', type=str, help='Single sentence to translate')
    parser.add_argument('--interactive', action='store_true', help='Start interactive translation mode')
    parser.add_argument('--batch', type=str, help='File containing sentences to translate')
    parser.add_argument('--output', type=str, help='Output file for batch translation')
    
    args = parser.parse_args()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if (hasattr(torch, 'has_mps') and torch.has_mps) or \
                       (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) else \
             "cpu"
    
    print(f"Using device: {device}")
    
    # Load configuration
    config = get_config()
    
    # Load model and tokenizers
    model, tokenizer_src, tokenizer_tgt = load_model_and_tokenizers(config, device)
    
    if model is None:
        print("Failed to load model. Please ensure training is complete.")
        return
    
    print("Model loaded successfully!\n")
    
    # Handle different modes
    if args.sentence:
        # Single sentence translation
        translation = translate_sentence(args.sentence, model, tokenizer_src, tokenizer_tgt, device, config)
        print(f"English: {args.sentence}")
        print(f"Italian: {translation}")
        
    elif args.interactive:
        # Interactive mode
        interactive_translation(model, tokenizer_src, tokenizer_tgt, device, config)
        
    elif args.batch:
        # Batch translation
        output_file = args.output or "translations.txt"
        batch_translation_from_file(args.batch, output_file, model, tokenizer_src, tokenizer_tgt, device, config)
        
    else:
        # Default: show some example translations
        print("🎯 Example Translations:")
        print("=" * 50)
        
        example_sentences = [
            "Hello, how are you?",
            "The weather is beautiful today.",
            "I love learning new languages.",
            "Good morning, have a great day!",
            "This is a wonderful place to visit."
        ]
        
        for sentence in example_sentences:
            translation = translate_sentence(sentence, model, tokenizer_src, tokenizer_tgt, device, config)
            print(f"EN: {sentence}")
            print(f"IT: {translation}\n")

if __name__ == "__main__":
    main()
