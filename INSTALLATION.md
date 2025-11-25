# Step by step installation

## Install the conda environment using environment.yaml 

`conda env create --name miniTHINGS --file=environment.yaml`

## Clone the ephyslib and macaquethings packages

Repositories: 

- https://github.com/KietzmannLab/ephyslib
- https://github.com/KietzmannLab/macaquethings

Packages should be cloned into the packages directory of this repository.

`git clone https://github.com/KietzmannLab/macaquethings.git ./packages/macaquethings` 

`git clone https://github.com/KietzmannLab/ephyslib.git ./packages/macaquethings`

## Install local packages with pip

`pip install -e ./packages/macaquethings`

`pip install -e ./packages/ephyslib`

## (On HPC only): Link the data to this project folder

`bash ./link_data.sh`
