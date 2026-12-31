"""Time 5 warm batch-one detector calls on bus.jpg without a tracker or renderer."""
from time import perf_counter
from statistics import median
from pathlib import Path
import platform
import json
import server
import cv2
import torch
import ultralytics

def measure():
    torch.set_num_threads(3)
    image=cv2.imread(str(server.ROOT/'bus.jpg'))
    if image is None:
        raise RuntimeError("Sample photo is missing")
    rows=[]
    for name in server.FILES:
        for _ in range(2):
            server.infer_array(name,'cpu',image,.25,960)
        samples=[]
        for _ in range(5):
            start=perf_counter()
            boxes,device=server.infer_array(name,'cpu',image,.25,960)
            samples.append(round(1000*(perf_counter()-start),2))
        row=dict(model=name,hardware=device,boxes=len(boxes),ms=samples,median_ms=median(samples))
        print(row,flush=True)
        rows.append(row)
    return dict(platform=platform.system(),architecture=platform.machine(),torch=torch.__version__,
                threads=torch.get_num_threads(),ultralytics=ultralytics.__version__,input='bus.jpg',
                input_size='YOLO 960, F3 640 / 1024',threshold=.25,warmup=2,models=rows)
if __name__=='__main__':
    destination=Path('results')/'cpu_measurement.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(measure(),indent=2))
    print('Saved',destination)
