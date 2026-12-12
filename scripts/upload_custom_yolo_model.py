from roboflow import Roboflow
from dotenv import load_dotenv
import os

load_dotenv()
version = 2 # int(input("Enter dataset version: "))
api_key = os.getenv('api_key')
rf = Roboflow(api_key=api_key)
workspace = rf.workspace("segmentationvideo")
project = workspace.project("pcc-video-distress-1")
version = project.version(version)
# model = version.model
# print(model)
version.deploy(
    model_type="yolov11",
    model_path="/home/dxcheng/pcc_video_inference/runs/segment/train-61_20260412/weights", 
    filename="best.pt"
)
print("Deployment successful!")