# Convenience targets. Override preset with:  make train PRESET=deploy
PRESET ?= demo
PY     ?= python3

.PHONY: setup download prepare split data train eval export demo deploy-model all clean

setup:        ; pip install -r requirements.txt
download:     ; $(PY) scripts/01_download_dataset.py
prepare:      ; $(PY) scripts/02_prepare_dataset.py
split:        ; $(PY) scripts/03_split_dataset.py
data: download prepare split

train:        ; $(PY) scripts/train.py --preset $(PRESET)
eval:         ; $(PY) scripts/evaluate.py --preset $(PRESET)
export:       ; $(PY) scripts/export_tflite.py --preset $(PRESET)
demo:         ; $(PY) scripts/webcam_infer.py --preset $(PRESET)

# Full build for one preset: train -> export -> evaluate INT8
all: train export
	$(PY) scripts/evaluate.py --preset $(PRESET) \
	  --tflite $$(ls models/$(PRESET)_*_int8.tflite | head -1)

clean:        ; rm -rf data/raw data/processed data/splits models/*.keras \
	models/*.tflite models/*.json logs/*.log logs/*.png logs/*.csv logs/*.txt
