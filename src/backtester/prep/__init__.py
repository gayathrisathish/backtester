"""Phase 1 data preparation: constituents, download, storage, cleaning, calendar, eligibility.

This package uses pandas freely because it runs BEFORE a backtest, never inside the event loop.
Only download.py talks to the internet; everything a backtest needs is read from Parquet.
"""
