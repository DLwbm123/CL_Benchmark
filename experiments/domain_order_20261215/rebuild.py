"""Offline aggregate analysis from the study directory. This script has no training path."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'src'))
import report
import figures
if __name__=='__main__':
    report.make()
    figures.build(here/'tables/scores.csv',here/'figures')
    print('Wrote five tables, a result note and two figures.')
