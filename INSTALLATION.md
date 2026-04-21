# Step by step installation

## Install the conda environment using environment.yaml

`conda env create --name miniTHINGS --file=environment.yaml`

Note: the env file has not been updated in a while. It is possible that some dependencies (like torch) may be missing. This is a todo - please let me know if anything is missing.

## Install local packages with pip

`pip install -e ./packages/macaquethings`

`pip install -e ./packages/ephyslib`

## (On HPC only): Link the data to this project folder

`bash ./link_data.sh`

This creates a symlink for the datasets to the ./datasets folder of this repository. All included scripts expect the files to live there. If you are a member in the klkab group on the HPC you should have read access (and no write access) to these files. Regardless, please treat the linked folders as read-only. Any datasets you want to add should be added in your own folder (e.g. directly in ./datasets). Please let me know if read access is missing for any of these files.
