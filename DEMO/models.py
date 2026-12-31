import torch, torchvision, cv2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
import numpy as np

def faster():
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    m=fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,
        min_size=640,max_size=1024,box_score_thresh=.001,box_detections_per_img=300)
    def freeze(parent):
        for name,child in parent.named_children():
            if isinstance(child,torch.nn.BatchNorm2d):
                setattr(parent,name,torchvision.ops.FrozenBatchNorm2d(child.num_features,eps=1e-5))
            else: freeze(child)
    freeze(m.backbone.body)
    m.roi_heads.box_predictor=FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,2)
    return m

def tensor(bgr):
    return torch.from_numpy(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255

class Detector:
    def __init__(self,path,device):
        self.device=device
        self.yolo=str(path).endswith('.pt')
        if self.yolo:
            self.model=YOLO(str(path))
            names=self.model.names
            names=names if isinstance(names,dict) else dict(enumerate(names))
            self.person_ids=[int(k) for k,v in names.items() if str(v).strip().lower() in ('person','pedestrian')]
            if not self.person_ids:raise ValueError('No person class found in detector.')
            if len(names)!=1:raise ValueError('Expected a one-class CONTINUUM checkpoint.')
        else:
            self.model=faster()
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state.get("run")!="F3": raise ValueError("Expected F3")
            for key in ('model_state_dict','state_dict','model'):
                if isinstance(state.get(key),dict):
                    state=state[key]
                    break
            self.model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
            self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self,image,size=640):
        if self.yolo:
            r=self.model.predict(image,imgsz=size,device=self.device,conf=.001,rect=False,
                                 max_det=300,classes=self.person_ids,verbose=False)[0].boxes
            return torch.cat([r.xyxy,r.conf[:,None]],1).cpu().numpy()
        r=self.model([tensor(image).to(self.device)])[0]
        return torch.cat([r['boxes'],r['scores'][:,None]],1)[r['labels']==1].cpu().numpy()
