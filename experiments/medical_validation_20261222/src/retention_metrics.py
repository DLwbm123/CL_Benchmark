"""Apply the manuscript's positive-acquisition index set to the full stored matrix."""
from common import *
import statistics as st
def retention(final,diag):
    eligible=diag[:-1]>0
    if not eligible.any():return None
    return float(100*(final[:-1][eligible]/diag[:-1][eligible]-1).mean())
