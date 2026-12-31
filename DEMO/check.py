"""Offline checks with synthetic boxes. No training data required."""
from tracking import score,gaps,Tracker
frames=[([[1,[t,0,t+12,20]]],[[t,0,t+12,20,.9]]) for t in range(100)]
assert score(frames,0,'Skip')['IDF1']==1
assert score(frames,0,'Skip')['MOTA']==1
assert score(frames,30,'Skip')['gap_recall']==0
assert score(frames,20,'Velocity')['gap_recall']>.9
assert gaps(100,10)<gaps(100,20)
assert score([([],[])],0,'Skip')['IDF1']==0
assert score([([[1,[1,2,3,4]]],[])],0,'Skip')['MOTA']==0
assert Tracker().step(0,None,'Hold')==[]
print('Tracking checks passed')
