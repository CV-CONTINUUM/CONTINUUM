"""Run with the local launcher's Python interpreter."""
import server,cv2
image=cv2.imread(str(server.ROOT/'bus.jpg'))
if image is None:raise RuntimeError('Missing sample image')
for name in server.FILES:
    boxes,device=server.infer_array(name,'cpu',image,.25,960)
    if not boxes:raise RuntimeError(f'No sample detections from {name}')
    print(name,'verified on CPU, people detected',len(boxes),flush=True)
