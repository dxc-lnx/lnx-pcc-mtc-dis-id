# upload versioned custom YOLOv11 model to Roboflow
from roboflow import Roboflow
from dotenv import load_dotenv
import os

load_dotenv()
version = int(input("Enter dataset version: ")) # currently it is 1
api_key = os.getenv('api_key')
rf = Roboflow(api_key=api_key)
workspace = rf.workspace("segmentationvideo")
project = workspace.project("pcc-video-distress-1")
version = project.version(version)

version.deploy(
    model_type="yolov11",
    model_path="/home/dxcheng/pcc_video_inference/weights/", 
    filename="best_61_20251214.pt"
)
print("Deployment successful!")