"""
kite_auth.py — Zerodha Kite Connect Authentication + Flask Auto-Login Server

Provides two modes:
  1. Flask Server Mode (recommended):
     - Run `python kite_auth.py` to start the auto-login server
     - Click the login URL, authenticate with Zerodha
     - The server automatically captures the token — no copy-pasting needed
     - Server shuts down after successful login

  2. Programmatic Mode:
     - Call `get_kite()` to get an authenticated KiteConnect instance
     - Automatically loads today's saved session if available
     - If no session exists, falls back to manual token entry

Usage:
    # Start Flask login server (run this every morning before market):
    python kite_auth.py

    # In other scripts:
    from kite_auth import get_kite
    kite = get_kite()
"""

import os
import sys
import io
import json
import time
import logging
import webbrowser
import threading
from datetime import datetime, date

# Fix Windows console encoding for Unicode symbols
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

from kiteconnect import KiteConnect

from live_config import (
    KITE_API_KEY, KITE_API_SECRET,
    SESSIONS_DIR, LOGIN_SERVER_HOST, LOGIN_SERVER_PORT, REDIRECT_URL,
)

logger = logging.getLogger(__name__)

# =================== SESSION PERSISTENCE ===================

def _session_file() -> str:
    """Path to today's session file."""
    today = date.today().strftime("%Y-%m-%d")
    return os.path.join(SESSIONS_DIR, f"kite_session_{today}.json")


def save_session(access_token: str):
    """Save the access token for today."""
    data = {
        "access_token": access_token,
        "api_key": KITE_API_KEY,
        "created_at": datetime.now().isoformat(),
        "date": date.today().strftime("%Y-%m-%d"),
    }
    with open(_session_file(), "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Session saved to {_session_file()}")

    # Also save to .env
    env_file = ".env"
    if os.path.exists(env_file):
        try:
            with open(env_file, "r") as f:
                lines = f.readlines()
            
            updated = False
            for i, line in enumerate(lines):
                if line.strip().startswith("access_token") and "=" in line:
                    lines[i] = f'access_token = "{access_token}"\n'
                    updated = True
                    break
                    
            if not updated:
                if lines and not lines[-1].endswith("\n"):
                    lines[-1] = lines[-1] + "\n"
                lines.append(f'access_token = "{access_token}"\n')
                
            with open(env_file, "w") as f:
                f.writelines(lines)
            logger.info("Access token copied to .env file")
        except Exception as e:
            logger.warning(f"Could not update .env file: {e}")


def load_session() -> str | None:
    """Load today's access token if it exists."""
    sf = _session_file()
    if not os.path.exists(sf):
        return None
    try:
        with open(sf, "r") as f:
            data = json.load(f)
        if data.get("date") != date.today().strftime("%Y-%m-%d"):
            return None
        return data.get("access_token")
    except Exception as e:
        logger.warning(f"Could not load session: {e}")
        return None


# =================== FLASK AUTO-LOGIN SERVER ===================

def run_login_server() -> str | None:
    """
    Start a Flask web server that handles the Zerodha OAuth callback.
    Opens the login URL in the browser, waits for callback, extracts token.
    Returns the access_token on success, None on failure.
    """
    try:
        from flask import Flask, request
    except ImportError:
        print("❌ Flask not installed. Run: pip install flask")
        return None

    app = Flask(__name__)
    # Suppress Flask's default logging
    flask_log = logging.getLogger("werkzeug")
    flask_log.setLevel(logging.ERROR)

    result = {"access_token": None, "error": None}
    kite = KiteConnect(api_key=KITE_API_KEY)

    @app.route("/callback")
    def callback():
        """Handle the OAuth callback from Zerodha."""
        request_token = request.args.get("request_token")
        status = request.args.get("status")

        if status != "success" or not request_token:
            result["error"] = f"Login failed. Status: {status}"
            return f"""
            <html><body style="background:#0a0a14;color:#ef4444;font-family:Inter,sans-serif;
            display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
            <div style="text-align:center">
                <h1>❌ Login Failed</h1>
                <p>Status: {status}</p>
                <p>You can close this window.</p>
            </div></body></html>
            """

        try:
            data = kite.generate_session(request_token, api_secret=KITE_API_SECRET)
            access_token = data["access_token"]
            result["access_token"] = access_token
            save_session(access_token)

            # Schedule server shutdown
            threading.Thread(target=_shutdown_server, daemon=True).start()

            return f"""
            <html><body style="background:#0a0a14;color:#00d4aa;font-family:Inter,sans-serif;
            display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
            <div style="text-align:center">
                <h1>✅ Login Successful!</h1>
                <p style="color:#8b97a8">Access token generated and saved.</p>
                <p style="color:#4facfe;font-family:monospace;font-size:0.8rem">
                    Token: {access_token[:10]}...{access_token[-6:]}
                </p>
                <p style="color:#8b97a8;margin-top:20px">
                    You can close this window.<br>
                    The live scanner is ready to start.
                </p>
            </div></body></html>
            """
        except Exception as e:
            result["error"] = str(e)
            return f"""
            <html><body style="background:#0a0a14;color:#ef4444;font-family:Inter,sans-serif;
            display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
            <div style="text-align:center">
                <h1>❌ Token Generation Failed</h1>
                <p>{e}</p>
                <p>You can close this window and try again.</p>
            </div></body></html>
            """

    @app.route("/health")
    def health():
        return "OK"

    def _shutdown_server():
        """Shutdown Flask after a brief delay (let response render)."""
        time.sleep(2)
        os._exit(0)

    # Generate login URL (redirect to our Flask server)
    login_url = kite.login_url()

    print()
    print("=" * 60)
    print("  🔐 ZERODHA AUTO-LOGIN SERVER")
    print("=" * 60)
    print(f"  Login server running on: http://{LOGIN_SERVER_HOST}:{LOGIN_SERVER_PORT}")
    print(f"  Opening Zerodha login in your browser...")
    print()
    print(f"  If the browser doesn't open automatically, visit:")
    print(f"  {login_url}")
    print()
    print("  Waiting for you to log in...")
    print("=" * 60)

    # Open browser to login URL
    webbrowser.open(login_url)

    # Run Flask (blocking)
    app.run(host=LOGIN_SERVER_HOST, port=LOGIN_SERVER_PORT, debug=False)

    return result.get("access_token")


# =================== MANUAL LOGIN FALLBACK ===================

def manual_login() -> str | None:
    """Fallback: manual request_token entry (same as POC)."""
    kite = KiteConnect(api_key=KITE_API_KEY)

    print()
    print("=" * 60)
    print("  🔐 ZERODHA MANUAL LOGIN")
    print("=" * 60)
    print("  1. Open this URL in your browser:")
    print(f"     {kite.login_url()}")
    print()
    print("  2. After login, copy the 'request_token' from the redirect URL")
    print("  3. Paste it below:")
    print("=" * 60)

    request_token = input("\n  Enter request_token: ").strip()

    try:
        data = kite.generate_session(request_token, api_secret=KITE_API_SECRET)
        access_token = data["access_token"]
        save_session(access_token)
        print(f"\n  ✅ Login successful! Token: {access_token[:10]}...{access_token[-6:]}")
        return access_token
    except Exception as e:
        print(f"\n  ❌ Login failed: {e}")
        return None


# =================== PUBLIC API ===================

def get_kite(force_login: bool = False) -> KiteConnect | None:
    """
    Get an authenticated KiteConnect instance.

    Flow:
      1. Check if today's session is saved locally
      2. If yes, validate it and return
      3. If no, prompt for login

    Args:
        force_login: If True, ignore saved session and re-login.

    Returns:
        Authenticated KiteConnect instance, or None on failure.
    """
    if not KITE_API_KEY or not KITE_API_SECRET:
        print("❌ KITE_API_KEY and KITE_API_SECRET must be set in .env file.")
        return None

    kite = KiteConnect(api_key=KITE_API_KEY)

    # Try loading today's saved session
    if not force_login:
        access_token = load_session()
        if access_token:
            kite.set_access_token(access_token)
            # Validate the token
            try:
                profile = kite.profile()
                print(f"✅ Authenticated as: {profile.get('user_name', 'Unknown')} ({profile.get('user_id', '')})")
                return kite
            except Exception:
                print("⚠️  Saved session expired. Need to re-login.")

    # No valid session — try manual login
    access_token = manual_login()
    if access_token:
        kite.set_access_token(access_token)
        return kite

    return None


# =================== STANDALONE: Run Flask Login Server ===================

if __name__ == "__main__":
    # Check if already logged in today
    existing_token = load_session()
    if existing_token:
        kite = KiteConnect(api_key=KITE_API_KEY)
        kite.set_access_token(existing_token)
        try:
            profile = kite.profile()
            print(f"\n✅ Already logged in today as: {profile.get('user_name', '')} ({profile.get('user_id', '')})")
            print("   No need to log in again. Session is valid.")

            choice = input("\n   Do you want to re-login anyway? (y/N): ").strip().lower()
            if choice not in ("y", "yes"):
                sys.exit(0)
        except Exception:
            print("⚠️  Saved session is invalid. Starting login server...")

    # Start the Flask auto-login server
    print("\n🚀 Starting auto-login server...")
    run_login_server()
