from simulator import draws
from evaluate import evaluate
import numpy as np
x=draws(100000,2880)
out=evaluate(x,np.arange(len(x))%101==0,np.arange(len(x))//1440,.98)
assert len(out["day_deletion"])==2
assert out["all"]["age_max"]==719
assert out["pb"]["alerts"]>=out["static"]["alerts"]
print("PASS | 2880 synthetic minutes | four arms | six gaps | two day omissions")

