#!/usr/bin/env python3
"""
Training Monitor Script
======================

Real-time monitoring script for transformer training.
Shows GPU usage, memory consumption, and training progress.

Usage:
    python monitor_training.py

Run this in a separate terminal while training is running.
"""

import time
import os
import psutil
import torch
from pathlib import Path
from datetime import datetime

def get_mps_usage():
    """Get MPS (Mac GPU) usage if available"""
    try:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # MPS doesn't have direct memory query like CUDA
            # We'll show that MPS is being used
            return "MPS Active", "N/A"
        else:
            return "MPS Not Available", "0 MB"
    except:
        return "MPS Error", "0 MB"

def get_system_stats():
    """Get system resource usage"""
    try:
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        
        # Memory usage
        memory = psutil.virtual_memory()
        memory_used = memory.used / (1024**3)  # GB
        memory_total = memory.total / (1024**3)  # GB
        memory_percent = memory.percent
        
        # Disk usage for current directory
        disk = psutil.disk_usage('.')
        disk_used = disk.used / (1024**3)  # GB
        disk_total = disk.total / (1024**3)  # GB
        
        return {
            'cpu_percent': cpu_percent,
            'memory_used': memory_used,
            'memory_total': memory_total,
            'memory_percent': memory_percent,
            'disk_used': disk_used,
            'disk_total': disk_total
        }
    except Exception as e:
        return {'error': str(e)}

def get_training_progress():
    """Check training progress from log files"""
    log_dir = Path("training_logs")
    if not log_dir.exists():
        return "No training logs found"
    
    # Find the most recent log file
    log_files = list(log_dir.glob("training_output_*.log"))
    if not log_files:
        return "No training output files found"
    
    latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
    
    try:
        with open(latest_log, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        # Get last few lines for current progress
        recent_lines = lines[-10:] if len(lines) > 10 else lines
        
        # Look for epoch information
        current_epoch = "Unknown"
        current_loss = "Unknown"
        
        for line in reversed(recent_lines):
            if "Epoch" in line and "%" in line:
                # Extract epoch info from tqdm progress bar
                if "Epoch" in line:
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if "Epoch" in part and i+1 < len(parts):
                            current_epoch = parts[i+1].replace(':', '')
                            break
                
                # Extract loss if present
                if "loss:" in line:
                    loss_part = line.split("loss:")[1].strip().split()[0]
                    current_loss = loss_part
                break
        
        return f"Epoch: {current_epoch}, Loss: {current_loss}"
        
    except Exception as e:
        return f"Error reading log: {e}"

def get_model_files():
    """Check for model weight files"""
    weights_dir = Path("opus_books_weights")
    if not weights_dir.exists():
        return "No weights directory"
    
    weight_files = list(weights_dir.glob("*.pt"))
    return f"{len(weight_files)} checkpoint(s) saved"

def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    """Main monitoring loop"""
    print("🔍 Transformer Training Monitor")
    print("Press Ctrl+C to stop monitoring")
    print("=" * 50)
    
    try:
        while True:
            clear_screen()
            
            print("🤖 TRANSFORMER TRAINING MONITOR")
            print("=" * 50)
            print(f"⏰ Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print()
            
            # GPU Status
            mps_status, mps_memory = get_mps_usage()
            print(f"🖥️  GPU Status: {mps_status}")
            print(f"💾 GPU Memory: {mps_memory}")
            print()
            
            # System Stats
            stats = get_system_stats()
            if 'error' not in stats:
                print(f"🔥 CPU Usage: {stats['cpu_percent']:.1f}%")
                print(f"🧠 RAM Usage: {stats['memory_used']:.1f}/{stats['memory_total']:.1f} GB ({stats['memory_percent']:.1f}%)")
                print(f"💿 Disk Usage: {stats['disk_used']:.1f}/{stats['disk_total']:.1f} GB")
            else:
                print(f"❌ System Stats Error: {stats['error']}")
            print()
            
            # Training Progress
            progress = get_training_progress()
            print(f"📈 Training Progress: {progress}")
            
            # Model Files
            model_info = get_model_files()
            print(f"💾 Model Files: {model_info}")
            print()
            
            # TensorBoard Info
            tensorboard_dir = Path("runs/tmodel")
            if tensorboard_dir.exists():
                tb_files = list(tensorboard_dir.glob("events.out.tfevents.*"))
                print(f"📊 TensorBoard: {len(tb_files)} event file(s)")
                print("   Run: tensorboard --logdir=runs/tmodel")
            else:
                print("📊 TensorBoard: No logs yet")
            
            print()
            print("=" * 50)
            print("Refreshing in 10 seconds... (Ctrl+C to stop)")
            
            time.sleep(10)
            
    except KeyboardInterrupt:
        print("\n\n👋 Monitoring stopped.")
    except Exception as e:
        print(f"\n❌ Monitor error: {e}")

if __name__ == "__main__":
    main()
