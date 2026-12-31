"""Run after setup with python check_display.py. No test video required."""
from display_rule import withheld_reason as reason
from recovery import Recovery

box=[0,0,25,100]
assert reason(1,box,None)=='no_history'
assert reason(5,box,[3,4]) is None
assert reason(6,box,[3,4])=='high_travel'
assert reason(6,box,[0,0]) is None
assert reason(7,box,[0,0])=='past_window'
assert reason(1,box,[float('nan'),0])=='high_travel'
for method in ('Display','Kalman'):
    t=Recovery()
    for _ in range(3):t.step([[0,0,30,100,.9]],method)
    for i in range(1,11):
        r=t.step(None,method)
        assert r['held']==r['raw']==1
        assert len(r['tracks']) == int(i<=6 or method=='Kalman')
    assert t.step([[0,0,30,100,.9]],method)['gap']==0
r=Recovery()
r.step([[0,0,30,100,.9]],'Display')
assert r.step(None,'Display')['withheld']=={'no_history':1}
print('Passed display, velocity boundary, hold, no history and reacquisition checks.')
