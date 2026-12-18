# Open3D avec CUDA (la roue Linux x86_64 officielle l'inclut) pour reconstruire un scan Kinect sur la carte graphique.
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libgomp1 libx11-6 libegl1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir open3d numpy pillow
# bibliothèques que la roue Open3D charge au démarrage
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libusb-1.0-0 libudev1 libxcb1 libglib2.0-0 libidn2-0 libtbb12 libcurl4 libssl3 && rm -rf /var/lib/apt/lists/*
WORKDIR /travail
# OpenCV (sans affichage) : points remarquables des images couleur, pour retrouver la position quand le suivi est perdu
RUN pip install --no-cache-dir opencv-python-headless
# SciPy : rotations progressives pour les corrections de l'éditeur de scan
RUN pip install --no-cache-dir scipy
