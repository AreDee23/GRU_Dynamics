# Step by step installation

## Install the conda environment using environment.yaml 

`conda env create --name miniTHINGS --file=environment.yaml`

## Install local packages with pip

`pip install -e ./packages/macaquethings`

`pip install -e ./packages/ephyslib`

## (On HPC only): Link the data to this project folder

`bash ./link_data.sh`
