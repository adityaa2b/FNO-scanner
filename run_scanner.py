"""
run_scanner.py — Unified Entry Point for FNO & Swing Scanners

Launches one or both scanners depending on command-line arguments.

Usage:
    python run_scanner.py                     # Run FNO scanner (default)
    python run_scanner.py --mode fno          # Run FNO scanner
    python run_scanner.py --mode swing        # Run Swing scanner
    python run_scanner.py --mode both         # Run both scanners
    python run_scanner.py --test              # Test mode (fewer stocks)
    python run_scanner.py --no-cache          # Skip data cache
"""

import sys
import os
import time
import signal
import threading
import logging
from datetime import datetime, date

# Add project dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_config import LOG_DIR

# Setup logging
log_file = os.path.join(LOG_DIR, f"scanner_{date.today():%Y-%m-%d}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("run_scanner")


def run_fno(test_mode, use_cache):
    """Run the F&O intraday scanner."""
    from fno_scanner import FnOScanner
    scanner = FnOScanner(test_mode=test_mode, use_cache=use_cache)
    scanner.start()
    return scanner


def run_swing(test_mode, use_cache):
    """Run the Swing 2-3 day scanner."""
    from swing_scanner import SwingScanner
    scanner = SwingScanner(test_mode=test_mode, use_cache=use_cache)
    scanner.start()
    return scanner


def main():
    args = sys.argv[1:]
    test_mode = "--test" in args
    no_cache = "--no-cache" in args

    # Parse mode
    mode = "fno"  # default
    if "--mode" in args:
        idx = args.index("--mode")
        if idx + 1 < len(args):
            mode = args[idx + 1].lower()

    print("\n" + "═" * 60)
    print("  ╔═══════════════════════════════════════════╗")
    print("  ║     LIVE MARKET SCANNER — v2.0            ║")
    print("  ╚═══════════════════════════════════════════╝")
    print(f"  Mode:     {mode.upper()}")
    print(f"  Test:     {'YES (reduced symbols)' if test_mode else 'NO (full universe)'}")
    print(f"  Cache:    {'DISABLED' if no_cache else 'ENABLED'}")
    print(f"  Date:     {datetime.now():%d-%b-%Y %H:%M IST}")
    print("═" * 60 + "\n")

    scanners = []
    use_cache = not no_cache

    if mode == "fno":
        print("  Starting F&O Intraday Scanner...")
        print("  Features: 10-Factor Technical + 5-Factor Options + Active Tracking\n")
        scanner = run_fno(test_mode, use_cache)
        scanners.append(scanner)

    elif mode == "swing":
        print("  Starting Swing 2-3 Day Scanner...")
        print("  Features: 9-Factor Technical + Active Tracking\n")
        scanner = run_swing(test_mode, use_cache)
        scanners.append(scanner)

    elif mode == "both":
        print("  Starting BOTH scanners in parallel...\n")

        # Run FNO in main thread, Swing in background thread
        # Both share the same Kite auth session
        fno_thread = threading.Thread(
            target=lambda: scanners.append(run_fno(test_mode, use_cache)),
            name="fno-scanner",
            daemon=True
        )
        swing_thread = threading.Thread(
            target=lambda: scanners.append(run_swing(test_mode, use_cache)),
            name="swing-scanner",
            daemon=True
        )

        fno_thread.start()
        time.sleep(3)  # Stagger launch slightly to allow clean initialization
        swing_thread.start()

        # Wait for both
        fno_thread.join()
        swing_thread.join()

    else:
        print(f"  Unknown mode: {mode}")
        print("  Use: --mode fno | swing | both")
        sys.exit(1)

    def shutdown_all(sig, frame):
        print("\n  Shutting down all scanners...")
        for s in scanners:
            try:
                s.shutdown()
            except Exception:
                pass
        os._exit(0)

    signal.signal(signal.SIGINT, shutdown_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
