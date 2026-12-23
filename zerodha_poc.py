import os
import logging
from kiteconnect import KiteConnect
from kiteconnect import KiteTicker

# Set up logging to see the WebSocket connection status
logging.basicConfig(level=logging.DEBUG)

# ============================================================================
# STEP 1: FILL IN YOUR API DETAILS HERE (or set KITE_API_KEY / KITE_API_SECRET)
# You get these from your Zerodha Kite Connect developer console (kite.trade)
# ============================================================================
API_KEY = os.getenv("KITE_API_KEY", "YOUR_API_KEY")
API_SECRET = os.getenv("KITE_API_SECRET", "YOUR_API_SECRET")

# For the proof-of-concept, we will subscribe to a couple of sample instrument tokens.
# 738561 = Reliance Industries (NSE)
# 256265 = Nifty 50 (NSE)
# You can find the full list of tokens at: https://api.kite.trade/instruments
TOKENS_TO_SUBSCRIBE = [738561, 256265] 

def get_access_token(kite):
    """
    Handles the manual login flow to generate the daily access token.
    """
    print("="*60)
    print("ZERODHA LOGIN REQUIRED")
    print("="*60)
    print("1. Please open this URL in your browser and log in to Zerodha:")
    print(f"   {kite.login_url()}")
    print("\n2. After successful login, you will be redirected to your Redirect URL.")
    print("3. Look at the URL in your browser's address bar. It will look like:")
    print("   https://your-redirect-url.com/?action=login&status=success&request_token=ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    print("\n4. Copy ONLY the 'request_token' part and paste it below.")
    print("="*60)
    
    request_token = input("Enter the request_token: ").strip()
    
    try:
        data = kite.generate_session(request_token, api_secret=API_SECRET)
        access_token = data["access_token"]
        print(f"\n[SUCCESS] Access Token generated: {access_token}")
        return access_token
    except Exception as e:
        print(f"\n[ERROR] Failed to generate access token: {e}")
        return None

def on_ticks(ws, ticks):
    """Callback to receive ticks."""
    print(f"Received ticks: {ticks}")
    # ticks is a list of dictionaries containing tick data
    for tick in ticks:
        instrument_token = tick.get('instrument_token')
        last_price = tick.get('last_price')
        print(f"Live Price for Token {instrument_token}: {last_price}")

def on_connect(ws, response):
    """Callback on successful connect."""
    print("Connected successfully to WebSocket!")
    # Subscribe to a list of instrument_tokens
    ws.subscribe(TOKENS_TO_SUBSCRIBE)
    # Set to 'mode_full' for complete market depth, 'mode_quote' for basic OHLCV, or 'mode_ltp' for just last price
    ws.set_mode(ws.MODE_QUOTE, TOKENS_TO_SUBSCRIBE)

def on_close(ws, code, reason):
    """Callback when connection is closed."""
    print(f"Connection closed: {code} - {reason}")

def main():
    if API_KEY == "YOUR_API_KEY" or API_SECRET == "YOUR_API_SECRET":
        print("Please edit this file and enter your API_KEY and API_SECRET before running.")
        return

    # Initialize KiteConnect object
    kite = KiteConnect(api_key=API_KEY)

    # 1. Get the access token via manual login
    access_token = get_access_token(kite)
    
    if not access_token:
        return

    # 2. Initialize KiteTicker (WebSocket)
    kws = KiteTicker(API_KEY, access_token)

    # 3. Assign callbacks
    kws.on_ticks = on_ticks
    kws.on_connect = on_connect
    kws.on_close = on_close

    print("\nStarting WebSocket... Press Ctrl+C to stop.")
    
    # 4. Start the WebSocket
    # threaded=True would run it in the background, but we want it to block here for the POC
    kws.connect(threaded=False)

if __name__ == "__main__":
    main()
