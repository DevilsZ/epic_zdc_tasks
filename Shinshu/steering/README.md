```console
ddsim --steeringFile n50.py \
      --compactFile $DETECTOR_PATH/$DETECTOR_CONFIG.xml \ # source epic/install/bin/thisepic.sh
      --outputFile outpath/neutron_20251031_N1000_50GeV_seed_1002.edm4hep.root \
      --random.seed 1002 \
      -G \
      -N 1000
 ```