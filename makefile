.PHONY: test test-slow process labels deliver venv

# download_class_v1:
# 	mkdir class_v1
# 	curl -L "https://app.roboflow.com/ds/yILgSS2eid?key=hNqKFrXGvb" > class_v1/roboflow.zip;
# 	unzip class_v1/roboflow.zip -d class_v1/

download_segment_data:
	mkdir data/2025spring/group6-2025-4-26
	curl -L "https://app.roboflow.com/ds/kX3FpbYcNO?key=yKgMWsHwKh" > data/2025spring/group6-2025-4-26/roboflow_group6-2025-4-26.zip; 
	unzip data/2025spring/group6-2025-4-26/roboflow_group6-2025-4-26.zip -d data/2025spring/group6-2025-4-26/; 
	# rm data/2025spring/group6-2025-4-26/roboflow_group6-2025-4-26.zip
	# # curl -L "https://app.roboflow.com/ds/h6XvKGUuM1?key=TyjokfIU1s" > segment_v2/roboflow.zip;
	# # unzip segment_v2/roboflow.zip -d segment_v2/

download_segment_prw_v6:
	mkdir data/segment_prw_v6
	curl -L "https://app.roboflow.com/ds/40EMWLdAM5?key=yGKv5KIe6u" > data/segment_prw_v6/roboflow.zip; 
	unzip data/segment_prw_v6/roboflow.zip -d data/segment_prw_v6/;
	rm data/segment_prw_v6/roboflow.zip

download_pcc_segment_v15:
	mkdir data/segment_v15
	curl -L "https://app.roboflow.com/ds/l006Iepgnu?key=R4zN8vXJTU" > data/segment_v15/download_pcc_segment_v15.zip; 
	unzip data/segment_v15/download_pcc_segment_v15.zip -d data/segment_v15/;

download_pcc_segment_v16:
	mkdir data/segment_v16
	curl -L "https://app.roboflow.com/ds/EqDfVi2LPK?key=FjZl7xjevy" > data/segment_v16/download_pcc_segment_v16.zip; 
	unzip data/segment_v16/download_pcc_segment_v16.zip -d data/segment_v16/;
# download_segment_v5_1:
# 	mkdir segment_v5_1
# 	curl -L "https://universe.roboflow.com/ds/z1A5GQH1RJ?key=u5c9T0EDtB" > segment_v5_1/roboflow.zip;
# 	unzip segment_v5_1/roboflow.zip -d segment_v5_1/
# 	mv segment_v5_1/test/labels/* segment_v5_1/train/labels/
# 	mv segment_v5_1/test/images/* segment_v5_1/train/images/

test:
	venv/bin/python -m pytest

test-slow:
	venv/bin/python -m pytest -m slow

# Process survey videos into per-slab distress CSVs (output/<PROJECT>/all_slabs.csv). See pcc_core/README.md.
# make process INPUT=data/Alameda2025-11-02 GPUS=0,1          (PROJECT defaults to the input folder name)
# make labels  INPUT=data/Alameda2025-11-02 GPUS=0,1          (same, plus images + YOLO-seg labels)
GPUS ?= 0
PROJECT_ARG = $(if $(PROJECT),--project $(PROJECT),)
process:
	@test -n "$(INPUT)" || { echo "usage: make process INPUT=<video or folder> [PROJECT=name] [GPUS=0,1] [ARGS=...]"; exit 2; }
	venv/bin/python -m pcc_core run --input $(INPUT) $(PROJECT_ARG) --gpus $(GPUS) $(ARGS)

labels:
	@test -n "$(INPUT)" || { echo "usage: make labels INPUT=<video or folder> [PROJECT=name] [GPUS=0,1] [ARGS=...]"; exit 2; }
	venv/bin/python -m pcc_core run --input $(INPUT) $(PROJECT_ARG) --gpus $(GPUS) --save-labels $(ARGS)

# Copy output/<PROJECT>/ into deliverables/<PROJECT>/ for clients, with a Google Earth map. See pcc_core/README.md.
# make deliver PROJECT=Alameda2025-11-02 ARGS="--kmz --force"
deliver:
	@test -n "$(PROJECT)" || { echo "usage: make deliver PROJECT=name [ARGS='--kmz --include-labels --force']"; exit 2; }
	venv/bin/python generate-pcc-deliverables.py --project $(PROJECT) $(ARGS)

clean-caches:
	rm -f data/segment_v12/train/labels.cache
	rm -f data/segment_v12/valid/labels.cache
	
train:
	venv/bin/python3 train_pcc.py

augment:
	venv/bin/python3 augment.py

dummy:
	venv/bin/python3 a.py

predict:
	venv/bin/python3 predict.py

pci_est:
	venv/bin/python3 pci_est.py

util:
	venv/bin/python3 utilities.py

train_tensor:
	venv/bin/python3 train_tensor.py

analyze:
	venv/bin/python3 analyze.py

build:
	python3 -m venv venv
	venv/bin/pip install -U pip
	venv/bin/pip install -r requirements.txt

build_1:
	python3 -m venv venv1
	venv1/bin/pip3 install -r requirements1.txt

cuda:
	wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
	sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
	wget https://developer.download.nvidia.com/compute/cuda/12.3.2/local_installers/cuda-repo-wsl-ubuntu-12-3-local_12.3.2-1_amd64.deb
	sudo dpkg -i cuda-repo-wsl-ubuntu-12-3-local_12.3.2-1_amd64.deb
	sudo cp /var/cuda-repo-wsl-ubuntu-12-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
	sudo apt-get update
	sudo apt-get -y install cuda-toolkit-12-3
