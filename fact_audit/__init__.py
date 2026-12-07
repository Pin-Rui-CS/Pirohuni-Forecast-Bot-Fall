"""Fact audit (design: https://claude.ai/artifact/KrfSyqXNckjRErjZCG4UTT).

Reads saved runs; never changes a forecast. Version 1 uses no models:

  modules.py      the bot's section names, call lanes and task labels -> research modules
  brief_share.py  facts in the brief by module: exclusive, shared, unmatched
  ledger.py       per module: model cost, free quota, requests, elapsed time, total work, output size
  v1.py           command line: run both over stored runs, write per-run files and a summary
"""
