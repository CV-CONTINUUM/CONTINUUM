"""Offline checks. Run with the launcher environment."""
from recovery import Recovery,interpolate
from video_job import mask
assert mask(60,25,dict(burst=1,offset=35))==set(range(13,38))
for method in ('Kalman','Velocity','Skip','Hold','M1'):
    r=Recovery()
    fs=[r.step([[t,5,t+30,90,.95]] if t<3 or t==11 else None,method) for t in range(12)]
    assert fs[3]['held']==1 and fs[10]['held']==1
    if method=='Kalman':
        assert fs[8]['tracks'] and fs[9]['tracks'] and fs[9]['raw']==1
    if method=='M1':
        assert not fs[5]['tracks']
        interpolate(fs)
        assert fs[5]['tracks'] and fs[5]['tracks'][0][2] is None
    if method=='Skip':assert not fs[4]['tracks']
    if method=='Hold':assert fs[4]['tracks'][0][1]==fs[2]['tracks'][0][1]
    if method=='Velocity':assert fs[5]['tracks'][0][1][0]>fs[2]['tracks'][0][1][0]
print('Recovery checks passed')
