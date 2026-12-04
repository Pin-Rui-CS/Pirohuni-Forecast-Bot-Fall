"""Fact-flow audit: which facts the bot fetched, and where each one went.

Reads a stored run; never runs inside the forecasting pipeline and never
changes a forecast. Design: https://claude.ai/artifact/LvncHBAkZiXPVxZsYQFvHU

Stages (this package holds 1-3 so far; the pilot is checkpoint A):
  1. collect  -- load a stored run (forecast.json, trace)          collect.py
  2. map      -- Steps (trace events + reads/writes) and Fetches    collect.py
                 (the source texts facts come from)
  3. extract  -- Facts from every Fetch, each with a quoted passage extract.py
                 that code finds in the text; code adds value lines
                 the model missed
  4. group, 5. follow, 6. count -- next checkpoint

Every Fact records decided_by: "code" or the model that answered.
"""
