import pandas as pd
import time

x=pd.Series([4,5,6,7,8])
b=x.mean()/2
degree=2*(x.sum())
print(degree)
step=10
round=0
while True:
    round+=1
    if round%100 == 0:
        step*=10
    if degree-10*b>0:
        b+=(degree/step)
    else:
        b-=(degree/step)
    print(((x-b)**2).sum())
    time.sleep(0.01)