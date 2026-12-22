from training import *
init()
assert P('state/history.done').exists()
check_steps()
save_complete('checks',passed=True)
