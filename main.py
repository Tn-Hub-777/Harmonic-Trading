import pandas as pd
from harmonic.pattern_engine import HarmonicEngine
from harmonic.signal_generator import generate_signal

TIMEFRAMES = ["5m", "15m", "1h"]
PATTERNS = ["gartley", "bat", "butterfly", "crab", "shark"]

engine = HarmonicEngine(PATTERNS)

def run_timeframe(df, timeframe):
    results = engine.detect(df)

    for pattern in results:
        signal = generate_signal(pattern)
        print(f"[{timeframe}] {pattern['pattern']} → {signal}")

# Example usage
if __name__ == "__main__":
    df_5m = pd.read_csv("data_5m.csv")
    df_15m = pd.read_csv("data_15m.csv")
    df_1h = pd.read_csv("data_1h.csv")

    run_timeframe(df_5m, "5m")
    run_timeframe(df_15m, "15m")
    run_timeframe(df_1h, "1h")

