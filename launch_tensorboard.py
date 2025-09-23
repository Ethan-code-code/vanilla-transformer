#!/usr/bin/env python3
"""
TensorBoard Launcher Script
==========================

Easy launcher for TensorBoard to monitor training progress.

Usage:
    python launch_tensorboard.py

This will start TensorBoard on http://localhost:6006
"""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

def main():
    """Launch TensorBoard for monitoring training"""
    
    # Check if runs directory exists
    runs_dir = Path("runs/tmodel")
    if not runs_dir.exists():
        print("❌ No training logs found!")
        print("   Make sure you've started training first.")
        print("   Expected directory: runs/tmodel")
        return
    
    print("🚀 Launching TensorBoard...")
    print("📊 Monitoring directory: runs/tmodel")
    print("🌐 URL: http://localhost:6006")
    print("⏹️  Press Ctrl+C to stop TensorBoard")
    print("=" * 50)
    
    try:
        # Launch TensorBoard
        process = subprocess.Popen([
            sys.executable, "-m", "tensorboard", 
            "--logdir=runs/tmodel", 
            "--port=6006",
            "--reload_interval=5"
        ])
        
        # Wait a moment for TensorBoard to start
        time.sleep(3)
        
        # Try to open browser
        try:
            webbrowser.open("http://localhost:6006")
            print("🌐 Browser opened automatically")
        except:
            print("🌐 Please open http://localhost:6006 in your browser")
        
        print("\n✅ TensorBoard is running!")
        print("   You can now monitor your training progress in the browser.")
        print("   Press Ctrl+C here to stop TensorBoard.")
        
        # Wait for process
        process.wait()
        
    except KeyboardInterrupt:
        print("\n⏹️  Stopping TensorBoard...")
        try:
            process.terminate()
        except:
            pass
        print("✅ TensorBoard stopped.")
    except Exception as e:
        print(f"❌ Error launching TensorBoard: {e}")

if __name__ == "__main__":
    main()
